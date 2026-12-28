"""v15 split MLA typed references, alternate views and rejection before mutation."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

from model2hardware import mla_linear_storage as product
from model2hardware.runtime_profile import MLALinearProfile, load_runtime_baseline
from tests.test_f09_mla_linear import PHASE, P, fixture
from tests.test_f09_remaining import metric


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_mla_profile(mode):
    profile = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_mla_linear_{mode}.json"))
    old = load_runtime_baseline(Path(f"evals/m2/kimi3_runtime_expert_workspace_{mode}.json"))
    assert isinstance(profile.activation, MLALinearProfile)
    assert not isinstance(old.activation, MLALinearProfile)
    evidence = product.mla_linear_evidence(Path("sources"), profile.activation)
    assert old.sha256 in evidence.assumptions[0]
    for key in (
        "mla_linear_case",
        "expert_workspace_case",
        "activation_access_case",
        "mla_sigmoid_case",
    ):
        with pytest.raises(ValueError):
            replace(profile, settings=tuple(s for s in profile.settings if s[0] != key)).validate()
    with pytest.raises(ValueError):
        replace(profile, sha256=old.sha256).validate()


def graph(mode="fused"):
    ir = Obj(tensors=[], storages=[], nodes=[])
    analysis = Obj(metrics=[])
    checkpoint = Obj(entries={}, files={"header"})
    layers = [*range(3, 92, 4), 92]
    config = dict(
        linear_attn_config={"full_attn_layers": [i + 1 for i in layers]},
        mla_use_output_gate=True,
        mla_use_nope=True,
        hidden_size=7168,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        qk_nope_head_dim=128,
        num_attention_heads=96,
        v_head_dim=128,
    )
    for i in layers:

        def layer(key, idx=i):
            return key.replace(".092.", f".{idx:03d}.")

        ts, stores, _, inputs, metrics, nodes = fixture()
        if mode == "materialized":
            for field in ("logical_read", "logical_write"):
                metrics[P + "output_sigmoid", field] = metric(24576)
        for user, keys in inputs.items():
            for key in keys:
                consumers = ts.setdefault(key, {}).setdefault("consumers", [])
                if user not in consumers:
                    consumers.append(user)
        for key, t in ts.items():
            t["id"] = layer(key)
            t["consumers"] = [layer(u) for u in t.get("consumers", [])]
            t["storage_id"] = layer(t.get("storage_id", key + ".storage"))
            if "producer" in t:
                t["producer"] = layer(t["producer"])
            if key.endswith(".weight"):
                k, n = t["shape"]["value"]
                role = key.split(".")[-2]
                ck = "kv_a_proj_with_mqa" if role == "kv_a_proj" else role
                name = f"language_model.model.layers.{i}.self_attn.{ck}.weight"
                checkpoint.entries[name] = Obj(
                    name=name, header="header", shape=(n, k), nbytes=2 * n * k, dtype="BF16"
                )
            ir.tensors.append(
                Obj(
                    evidence=["placeholder", "prior"],
                    **{k: Obj(**v) if isinstance(v, dict) else v for k, v in t.items()},
                )
            )
        ir.nodes.extend(Obj(id=layer(k), operator=v) for k, v in nodes.items())
        ir.storages.extend(
            Obj(id=layer(k), category=v["category"], capacity=Obj(**v["capacity"]))
            for k, v in stores.items()
        )
        analysis.metrics.extend(
            Obj(node_id=layer(k), name=n, metric=Obj(**v)) for (k, n), v in metrics.items()
        )
    return (
        ir,
        analysis,
        PHASE,
        Obj(reference=product.MLA_LINEAR_SPEC, status="conditional"),
        config,
        checkpoint,
        mode,
    )


@pytest.mark.parametrize("mode", ["fused", "materialized"])
def test_aliases(mode):
    args = graph(mode)
    ir = args[0]
    product.apply_mla_linear(*args)
    ts = {t.id: t for t in ir.tensors}
    caps = {s.id: s.capacity.value for s in ir.storages}
    assert len(caps) == 96
    for i in (*range(3, 92, 4), 92):
        base = P.replace(".092.", f".{i:03d}.")
        for owner, size, roles in [
            ("fused_qkv_a_proj", 4224, "q_a_proj kv_a_proj kv_latent kv_shared"),
            ("q_b_proj", 36864, "q_b_proj q_heads q_nope q_shared"),
            ("g_proj", 24576, "g_proj"),
            ("o_proj", 14336, "o_proj"),
        ]:
            sid = base + owner + ".out.storage"
            assert caps[sid] == size
            for role in roles.split():
                t = ts[base + role + ".out"]
                assert t.storage_id == sid and t.storage_dtype.value == "BF16"
                assert t.compute_dtype.value is t.accumulation_dtype.value is None
                assert t.evidence[1] == "prior"
        shared = ts[base + "q_shared.out"]
        assert shared.stored_shape.value == [96, 64] and shared.shape.value == [1, 1, 96, 64]
        assert "[36736, 36864) B" in shared.evidence[0].explanation


@pytest.mark.parametrize(
    "fault",
    [
        "profile",
        "gate",
        "nope",
        "header",
        "extra",
        "shape",
        "collision",
        "alias",
        "merged",
        "duplicate",
        "sigmoid",
        "consumer",
        "input",
        "source",
        "macs",
        "format",
    ],
)
def test_reject_before_rewriting(fault):
    args = graph()
    ir, analysis, _, proof, config, cp, _ = args
    ts = {t.id: t for t in ir.tensors}
    metrics = {(m.node_id, m.name): m.metric for m in analysis.metrics}
    weight = "language_model.model.layers.92.self_attn.kv_a_proj_with_mqa.weight"
    if fault == "profile":
        proof.status = "unknown"
    elif fault == "gate":
        config["mla_use_output_gate"] = False
    elif fault == "nope":
        config["mla_use_nope"] = False
    elif fault == "header":
        cp.entries[weight].header = "absent"
    elif fault == "extra":
        cp.entries[weight + "_scale"] = None
    elif fault == "shape":
        ts[P + "q_heads.out"].shape.value = [1, 1, 192, 96]
    elif fault == "collision":
        ir.storages.append(Obj(id=P + "fused_qkv_a_proj.out.storage"))
    elif fault == "alias":
        ts[P + "q_shared.out"].storage_id = P + "q_b_proj.out.storage"
    elif fault == "merged":
        metrics[P + "q_a_proj", "logical_write"].known_subtotal = 28800
    elif fault == "duplicate":
        metrics[P + "kv_a_proj", "logical_write"].known_subtotal = 1152
    elif fault == "sigmoid":
        metrics[P + "output_sigmoid", "logical_read"].known_subtotal = 24576
    elif fault == "consumer":
        ts[P + "q_nope.out"].consumers = []
    elif fault == "input":
        ts[P + "gate_mul.out"].consumers = []
    elif fault == "source":
        ts[P + "kv_a_proj.weight"].storage_id = P + "kv_a_proj.weight.storage"
    elif fault == "macs":
        metrics[P + "g_proj", "macs"].value = 0
    else:
        ts[P + "g_proj.out"].accumulation_dtype.value = "FP32"
    with pytest.raises(ValueError):
        product.apply_mla_linear(*args)
    assert ts[P.replace(".092.", ".003.") + "q_a_proj.out"].storage_dtype.value is None
    assert ir.storages[0].capacity.status == "unknown"


@pytest.mark.parametrize("offset", [0, 254, 258, 24576])
def test_reject_incorrect_head_offset(monkeypatch, offset):
    monkeypatch.setitem(product.SLICES, "q_shared", ("q_heads", 96, 64, offset))
    with pytest.raises(ValueError):
        product.verify_partitions()
