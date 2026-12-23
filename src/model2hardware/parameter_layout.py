"""Fixed K3 constructor shapes and logical slices shared by F05 audits and product."""

from collections import defaultdict
from math import prod
from typing import Any

from model2hardware.contracts import Tensor

Row = dict[str, Any]
# Keys denote logical IR weight roles. Values denote the actual load order.
KDA = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")
MLA = ("q_a_proj", "kv_a_proj", "g_proj")
READ_OWNERS = {
    "conv1d": ("weight", "product"),
    "dt_bias": ("dt_bias", "gate_bias"),
    "A_log": ("A_log", "a_exp"),
    "correction_bias": ("correction_bias", "corrected"),
}
KNOWN = set(READ_OWNERS) | {"kv_b_proj"}
WIDTH = {"BF16": 2, "F32": 4, "FP32": 4}


def check_config(c: dict[str, Any]) -> None:
    expected = dict(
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
    )
    linear = c["linear_attn_config"]
    if (
        any(type(c.get(k)) is not type(v) or c[k] != v for k, v in expected.items())
        or linear["use_full_rank_gate"] is not True
        or (linear["num_heads"], linear["head_dim"], linear["short_conv_kernel_size"])
        != (96, 128, 4)
        or linear["kda_layers"] != [i for i in range(1, 93) if i % 4]
        or c.get("head_dtype") is not None
    ):
        raise ValueError("outside unsharded BF16 parameter case")


def layout(phase: str, parts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build from fixed constructor dimensions, validating every contributing header."""
    inputs: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for part in parts:
        if ".block_sparse_moe.experts." in part["source"]:
            continue
        if part["count"] != 1:
            raise ValueError("expected individual nonexpert weight")
        key = part["tensor"] or part["source"]
        inputs[key].append(part)
    rows: list[dict[str, Any]] = []

    def emit(root: str, name: str, shape: list[int], family: str, *shards: tuple[str, int]) -> None:
        dtype = "FP32" if family in READ_OWNERS else "BF16"
        source_type = "F32" if family in READ_OWNERS or family == "kda_norm" else "BF16"
        tids = []
        sources = []
        offsets = []
        ck_bytes = 0
        offset = 0
        for suffix, width in shards or ((name, shape[0]),):
            key = root + suffix
            members = inputs.pop(key, [])
            if len(members) != (3 if family == "conv1d" else 1):
                raise ValueError("missing or duplicate parameter: " + key)
            if family == "conv1d" and [p["source"].split(".")[-2] for p in members] != [
                "q_conv1d",
                "k_conv1d",
                "v_conv1d",
            ]:
                raise ValueError("invalid stacked convolution")
            for p in members:
                header = [width // len(members), *shape[1:]]
                if family == "A_log":
                    header = [128]
                if (
                    p["formats"] != [{"dtype": source_type, "shape": header}]
                    or p["checkpoint_bytes"] != prod(header) * WIDTH[source_type]
                ):
                    raise ValueError("unexpected header: " + key)
                if p["tensor"] is not None and p["tensor"] not in tids:
                    tids.append(p["tensor"])
                sources.append(p["source"])
                offsets.append(offset)
                offset += width // len(members)
                ck_bytes += p["checkpoint_bytes"]
        if offset != shape[0]:
            raise ValueError("invalid parameter extent")
        rows.append(
            dict(
                parameter=root + name,
                family=family,
                tensors=tids,
                sources=sources,
                row_offsets=offsets,
                shape=shape,
                dtype=dtype,
                checkpoint_dtype=source_type,
                checkpoint_bytes=ck_bytes,
                payload_bytes=prod(shape) * WIDTH[dtype],
            )
        )

    base = phase + "."
    emit(base, "embedding.weight", [163840, 7168], "embedding")
    emit(base, "lm_head.projection.weight", [163840, 7168], "lm_head")
    emit(base, "output.final_norm.weight", [7168], "norm")
    emit(base, "final_attnres.score_norm.weight", [7168], "norm")
    emit(base, "final_attnres.score_weight", [1, 7168], "attnres_score")
    for i in range(93):
        layer = base + f"layer.{i:03d}."
        for site in ("pre_attention.", "pre_ffn."):
            emit(layer + site, "output_norm.weight", [7168], "norm")
            if i == 0 and site == "pre_attention.":
                # The constructor creates these even though Decode has no earlier blocks.
                for suffix, shape in (("norm", [7168]), ("proj", [1, 7168])):
                    emit(
                        "language_model.model.layers.0.",
                        "self_attention_res_" + suffix + ".weight",
                        shape,
                        "no_consumer",
                    )
            else:
                emit(layer + site, "score_norm.weight", [7168], "norm")
                emit(layer + site, "score_weight", [1, 7168], "attnres_score")
        a = layer + "attention."
        if i < 92 and (i + 1) % 4:
            emit(
                a,
                "in_proj_qkvgfab.weight",
                [49376, 7168],
                "kda_input",
                *(
                    (n + ".weight", w)
                    for n, w in zip(KDA, (12288, 12288, 12288, 12288, 128, 96), strict=True)
                ),
            )
            emit(a, "f_b_proj.weight", [12288, 128], "kda_linear")
            emit(a, "convolution.weight", [36864, 1, 4], "conv1d")
            emit(a, "output_norm.weight", [128], "kda_norm")
            emit(a, "recurrence.A_log", [96], "A_log")
            emit(a, "recurrence.dt_bias", [12288], "dt_bias")
        else:
            emit(
                a,
                "fused_qkv_a_g_proj.weight",
                [14400, 7168],
                "mla_input",
                *((n + ".weight", w) for n, w in zip(MLA, (1536, 576, 12288), strict=True)),
            )
            emit(a, "q_b_proj.weight", [18432, 1536], "mla_linear")
            emit(a, "q_norm.weight", [1536], "norm")
            emit(a, "kv_norm.weight", [512], "norm")
            emit(a, "kv_b_weight", [24576, 512], "kv_b_proj")
        emit(a, "o_proj.weight", [7168, 12288], "attention_output")
        f = layer + "ffn."
        if i:
            emit(f, "router.projection.weight", [896, 7168], "router_gate")
            emit(f, "router.correction_bias", [896], "correction_bias")
            emit(f, "routed_down_proj.weight", [3584, 7168], "latent")
            emit(f, "routed_up_proj.weight", [7168, 3584], "latent")
            emit(f, "routed_norm.weight", [3584], "norm")
            f += "shared."
        n = 6144 if i else 33792
        family = "shared" if i else "dense"
        emit(
            f,
            "gate_up_proj.weight",
            [2 * n, 7168],
            family,
            ("gate_proj.weight", n),
            ("up_proj.weight", n),
        )
        emit(f, "down_proj.weight", [7168, n], family)
    if inputs or len({r["parameter"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate parameter coverage")
    if len({s for r in rows for s in r["sources"]}) != sum(len(r["sources"]) for r in rows):
        raise ValueError("reused checkpoint source")
    return rows


# An owner denotes the logical use of a parameter slice, not a gather allocation.
USES = {
    "embedding": ("lookup", "embedding_lookup"),
    "norm": ("affine", "multiply"),
    "kda_norm": ("affine", "multiply"),
    "conv1d": ("product", "multiply"),
    "attnres_score": ("score_product", "multiply"),
    "dt_bias": ("gate_bias", "add"),
    "A_log": ("a_exp", "exp"),
    "correction_bias": ("corrected", "add"),
}


def ordinary_uses(
    row: Row, tensors: dict[str, Tensor], ops: dict[str, str | None]
) -> dict[str, int]:
    family, keys, size = row["family"], row["tensors"], row["payload_bytes"]
    if family == "no_consumer":
        if keys:
            raise ValueError("unexpected Decode consumer")
        return {}
    if family == "kv_b_proj":
        prefix = keys[0].removesuffix("kv_b_weight")
        # F05-B checked both view edges, their zero reads and the actual consumers.
        return {prefix + name: size // 2 for name in ("q_absorb", "v_expand")}
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("invalid parameter members")
    if len(keys) == 1:
        sizes = [size]
    else:
        starts = row["row_offsets"]
        ends = starts[1:] + row["shape"][:1]
        stride = prod(row["shape"][1:]) * WIDTH[row["dtype"]]
        sizes = [(end - start) * stride for start, end in zip(starts, ends, strict=True)]
        if starts[0] != 0 or min(sizes) <= 0 or sum(sizes) != size:
            raise ValueError("invalid fused partition")
    if family == "embedding":
        if row["shape"] != [163840, 7168] or size != 163840 * 7168 * 2:
            raise ValueError("unexpected vocabulary")
        sizes = [7168 * 2]
    uses = {}
    for key, amount in zip(keys, sizes, strict=True):
        if family in USES:
            suffix, op = USES[family]
            owner = key.rsplit(".", 1)[0] + "." + suffix
        else:
            owner, op = key.removesuffix(".weight"), "matmul"
        if tensors[key].consumers != [owner] or ops.get(owner) != op or owner in uses:
            raise ValueError("incorrect weight consumer: " + key)
        uses[owner] = amount
    return uses
