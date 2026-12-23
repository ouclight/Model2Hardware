from math import prod
from types import SimpleNamespace as Obj

import pytest

from model2hardware.ordinary_layout import check_config, layout, reconcile
from model2hardware.weight_binding import weight_bindings


@pytest.fixture
def config():
    return dict(
        dtype="bfloat16",
        tie_word_embeddings=False,
        mla_use_output_gate=True,
        vocab_size=163840,
        hidden_size=7168,
        num_shared_experts=2,
        intermediate_size=33792,
        q_lora_rank=1536,
        kv_lora_rank=512,
        num_attention_heads=96,
        v_head_dim=128,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        num_hidden_layers=93,
        num_experts=896,
        routed_expert_hidden_size=3584,
        moe_intermediate_size=3072,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        linear_attn_config=dict(
            num_heads=96,
            head_dim=128,
            short_conv_kernel_size=4,
            use_full_rank_gate=True,
            kda_layers=[i for i in range(1, 93) if i % 4],
        ),
    )


@pytest.fixture
def parts(config):
    result = []
    for binding in weight_bindings(config, "decode"):
        for p in binding.parts:
            if p.experts:
                continue
            shape = [128] if p.narrow else list(p.shape)
            fp = p.name.endswith(
                ("conv1d.weight", "o_norm.weight", "A_log", "dt_bias", "e_score_correction_bias")
            )
            result.append(
                dict(
                    tensor=binding.tensor,
                    source=p.name,
                    formats=[dict(shape=shape, dtype="F32" if fp else "BF16")],
                    count=1,
                    checkpoint_bytes=prod(shape) * (4 if fp else 2),
                )
            )
    return result


def test_base_payload(config, parts):
    check_config(config)
    rows = layout("decode", parts)
    assert len(rows) == 1836
    assert len(parts) == 2460
    assert sum(r["payload_bytes"] for r in rows) == 113509540864 - 69 * (32 * 4 + 128 * 2)
    assert sum(r["payload_bytes"] for r in rows if not r["tensors"]) == 28672
    for r in rows:
        if r["family"] in ("embedding", "lm_head"):
            assert r["payload_bytes"] == 163840 * 7168 * 2
        if r["family"] == "router_gate":
            assert r["dtype"] == "BF16"
        if r["family"] == "kda_input":
            assert r["row_offsets"] == [0, 12288, 24576, 36864, 49152, 49280]
        if r["family"] == "mla_input":
            assert r["row_offsets"] == [0, 1536, 2112]
        if r["family"] == "kda_norm":
            assert (r["checkpoint_bytes"], r["payload_bytes"]) == (512, 256)
        if r["family"] == "A_log":
            assert (r["checkpoint_bytes"], r["payload_bytes"]) == (512, 384)


@pytest.mark.parametrize(
    "change", [dict(tie_word_embeddings=True), dict(vocab_size=163839), dict(head_dtype="float32")]
)
def test_config(config, change):
    with pytest.raises(ValueError):
        check_config(config | change)


@pytest.mark.parametrize("case", ["missing", "duplicate", "order", "dtype", "transpose", "reuse"])
def test_bad_input(parts, case):
    if case == "missing":
        parts.pop()
    elif case == "duplicate":
        parts.append(parts[0])
    elif case == "order":
        i = next(i for i, r in enumerate(parts) if r["source"].endswith("q_conv1d.weight"))
        parts[i], parts[i + 1] = parts[i + 1], parts[i]
    elif case == "dtype":
        next(r for r in parts if r["source"].endswith("o_norm.weight"))["formats"][0]["dtype"] = (
            "BF16"
        )
    elif case == "transpose":
        next(r for r in parts if r["source"].endswith("embed_tokens.weight"))["formats"][0][
            "shape"
        ].reverse()
    else:
        parts[-1]["source"] = parts[0]["source"]
    with pytest.raises(ValueError):
        layout("decode", parts)


@pytest.mark.parametrize("case", ["valid", "duplicate", "activation", "owner", "extra", "alias"])
def test_reconcile(case):
    rows = []
    tensors = []
    stores = []
    metrics = []
    for family, key, owner, value in [
        ("lm_head", "lm_head.projection.weight", "lm_head.projection", None),
        ("correction_bias", "router.correction_bias", "router.corrected", 3584),
    ]:
        known = value is not None
        if case == "owner" and known:
            owner = "wrong"
        sid = key + ".storage"
        rows.append(
            dict(
                family=family,
                dtype="FP32" if known else "BF16",
                tensors=[key],
                payload_bytes=value or 2348810240,
            )
        )
        tensors.append(
            Obj(
                id=key,
                storage_id=sid,
                producer=None,
                consumers=[owner],
                storage_dtype=Obj(value="FP32" if known else None),
            )
        )
        stores.append(
            Obj(
                id=sid,
                category="weight",
                capacity=Obj(status="known" if known else "unknown", value=value),
            )
        )
        metrics.append(
            Obj(
                node_id=owner,
                name="logical_read",
                metric=Obj(
                    value=value,
                    status="known" if known else "incomplete",
                    known_subtotal=None if known else 14336,
                ),
            )
        )
    artifact = Obj(ir=Obj(tensors=tensors, storages=stores), analysis=Obj(metrics=metrics))
    if case == "valid":
        reconcile(artifact, rows, set())
        assert [r["v4_read_credit_bytes"] for r in rows] == [0, 3584]
        return
    if case == "duplicate":
        rows.append(rows[-1])
    elif case == "activation":
        metrics[0].metric.known_subtotal += 1
    elif case == "extra":
        stores.append(Obj(id="ffn.selected_experts.extra", category="weight"))
    elif case == "alias":
        tensors.append(Obj(id="extra", storage_id=stores[-1].id))
    with pytest.raises(ValueError):
        reconcile(artifact, rows, set())


@pytest.fixture
def base_case(config, parts):
    from model2hardware.base_weights import BaseWeights
    from model2hardware.parameter_layout import KNOWN, USES
    from model2hardware.runtime_profile import WEIGHTS_PROFILE, load_runtime_baseline

    entries = {
        p["source"]: Obj(
            name=p["source"],
            header="file",
            nbytes=p["checkpoint_bytes"],
            shape=p["formats"][0]["shape"],
            dtype=p["formats"][0]["dtype"],
        )
        for p in parts
    }
    plan = BaseWeights(
        "decode",
        load_runtime_baseline(WEIGHTS_PROFILE),
        config,
        Obj(entries=entries, files={"file": None}),
    )
    rows = {k: r for r in layout("decode", parts) for k in r["tensors"]}
    ts = {}
    stores = {}
    ops = {"decode.layer.000": None}
    extras = {}
    for b in weight_bindings(config, "decode"):
        k = b.tensor
        if k is None:
            continue
        row = rows.get(k, {"family": "expert"})
        family = row["family"]
        sid = k + ".storage"
        known = family in KNOWN
        stores[sid] = Obj(
            id=sid,
            category="weight",
            capacity=Obj(
                status="known" if known else "unknown",
                value=row["payload_bytes"] if known else None,
            ),
        )
        if family == "kv_b_proj":
            owners = [k.removesuffix("kv_b_weight") + n for n in ("w_uk", "w_uv")]
            for owner in owners:
                ts[owner + ".out"] = Obj(id=owner + ".out", storage_id=sid, role="intermediate")
        else:
            if family in USES:
                suffix, op = USES[family]
                node = k.rsplit(".", 1)[0] + "." + suffix
            else:
                node, op = k.removesuffix(".weight"), "matmul"
            ops[node] = op
            owners = [node]
        ts[k] = Obj(
            id=k,
            storage_id=sid,
            role="weight",
            producer=None,
            consumers=owners,
            shape=Obj(value=list(b.logical_shape)),
            stored_shape=Obj(value=row["shape"] if known else None),
            storage_dtype=Obj(value=row["dtype"] if known else None),
            evidence=[],
        )
        if family in ("conv1d", "kda_norm"):
            name = k.removesuffix(".weight")
            copy = name + ".runtime.decode_weight"
            stores[copy] = Obj(id=copy, category="weight", capacity=Obj(status="known", value=0))
            extras[name] = {copy}
    ir = Obj(
        tensors=list(ts.values()),
        storages=list(stores.values()),
        nodes=[Obj(id=k, operator=v) for k, v in ops.items()],
    )
    return ir, plan, extras, ts, stores


def test_base_capacity(base_case):
    from model2hardware.base_weights import apply_base_weights

    ir, plan, extras, ts, old = base_case
    added = apply_base_weights(ir, plan, extras)
    stores = {s.id: s for s in ir.storages}
    assert len(stores) == 1836 + 276 + 138
    assert sum(stores[k].capacity.value for k in added) == 112861089024
    assert sum(stores[k].capacity.value for k in extras["decode.layer.000"]) == 28672
    for name in ("decode.layer.000.attention.q_proj", "decode.layer.000.attention.b_proj"):
        t = ts[name + ".weight"]
        assert t.storage_id == "decode.layer.000.attention.in_proj_qkvgfab.weight.storage"
        assert stores[t.storage_id].capacity.value == 49376 * 7168 * 2
        assert name + ".weight.storage" not in stores
        assert t.stored_shape.value == list(reversed(t.shape.value))
    assert ts["decode.layer.000.attention.output_norm.weight"].storage_dtype.value == "BF16"
    assert (
        ts["decode.embedding.weight"].storage_id
        != ts["decode.lm_head.projection.weight"].storage_id
    )
    for k in old.keys() - added:
        if k in stores:
            assert stores[k] is old[k]
    with pytest.raises(ValueError):
        apply_base_weights(ir, plan, extras)


@pytest.mark.parametrize(
    "fault",
    [
        "orphan",
        "alias",
        "copy",
        "owner",
        "extra",
        "missing",
        "shape",
        "consumer",
        "credited",
        "profile",
        "expert",
        "collision",
    ],
)
def test_invalid_base_capacity(base_case, fault):
    from dataclasses import replace

    from model2hardware.base_weights import apply_base_weights
    from model2hardware.runtime_profile import SEMANTICS_PROFILE, load_runtime_baseline

    ir, plan, extras, ts, stores = base_case
    first = "decode.layer.000.attention."
    q = ts[first + "q_proj.weight"]
    if fault == "orphan":
        ir.storages.append(Obj(id="stale", category="weight"))
    elif fault == "alias":
        q.storage_id = ts["decode.layer.001.attention.q_proj.weight"].storage_id
    elif fault == "copy":
        stores[first + "output_norm.runtime.decode_weight"].capacity.value = 512
    elif fault == "owner":
        extras["decode.layer.000"] = extras.pop(first + "convolution")
    elif fault == "extra":
        extras["decode.layer.000"] = {q.storage_id}
    elif fault == "missing":
        plan.checkpoint.entries.pop("language_model.model.layers.0.self_attention_res_norm.weight")
    elif fault == "shape":
        q.shape.value.reverse()
    elif fault == "consumer":
        q.consumers = [first + "k_proj"]
    elif fault == "credited":
        stores[first + "recurrence.A_log.storage"].capacity.value = 512
    elif fault == "profile":
        plan = replace(plan, profile=load_runtime_baseline(SEMANTICS_PROFILE))
    elif fault == "expert":
        stores["decode.layer.001.ffn.selected_experts.gate_bank.storage"].capacity.status = "known"
    elif fault == "collision":
        ir.storages.append(Obj(id=first + "in_proj_qkvgfab.weight.storage", category="activation"))
    with pytest.raises(ValueError):
        apply_base_weights(ir, plan, extras)
    assert ts["decode.embedding.weight"].storage_dtype.value is None
