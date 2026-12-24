"""Pure KDA and MLA activation plans shared by the pinned audits and v7."""

from typing import Any

Row = dict[str, Any]


def additions() -> list[Row]:
    """Charges missing from v6. One owner for the merged projection and explicit copy."""
    return [
        dict(operation=op, owner=owner, read_bytes=r, write_bytes=w)
        for op, owner, r, w in (
            ("in_proj_qkvgfab", "q_proj", 14336, 98752),
            ("f_b_proj", "f_b_proj", 256, 24576),
            ("raw_g", "recurrence.gate_bias", 24576, 0),
            ("raw_beta", "recurrence.beta_sigmoid", 192, 0),
            ("recurrent_tmp", "recurrence.cast_back", 0, 24576),
            ("copy_to_core", "runtime.copy_to_core", 24576, 24576),
            ("o_proj", "o_proj", 24576, 14336),
        )
    ]


def plan(split: bool, materialized: bool) -> Row:
    """Projection grouping and gate lowering are independent. Exclude old F03 charges."""
    if type(split) is not bool or type(materialized) is not bool:
        raise ValueError("explicit projection and gate conditions required")
    hidden = 7168 * 2
    q, kv, shared = 1536 * 2, 512 * 2, 64 * 2
    gate = 96 * 128 * 2
    qkv = q + kv + shared
    ops = [("q_a_proj", hidden, qkv if split else qkv + gate)]
    if split:
        ops.append(("g_proj", hidden, gate))
    ops.extend([("q_norm.affine", q, q), ("kv_norm.affine", kv, kv), ("q_b_proj", q, 96 * 192 * 2)])
    if materialized:
        ops.append(("output_sigmoid", gate, gate))
    ops.extend([("gate_mul", 2 * gate, gate), ("o_proj", gate, hidden)])
    return dict(
        selected=False,
        split_gate_projection=split,
        materialized_sigmoid=materialized,
        projection_views={
            "q_a_proj": ["qkv", 0, q],
            "kv_latent": ["qkv", q, kv],
            "kv_shared": ["qkv", q + kv, shared],
            "g_proj": ["gate", 0, gate] if split else ["qkv", qkv, gate],
        },
        operations=[dict(owner=owner, read_bytes=r, write_bytes=w) for owner, r, w in ops],
        read_per_layer=sum(r for _, r, _ in ops),
        write_per_layer=sum(w for _, _, w in ops),
    )
