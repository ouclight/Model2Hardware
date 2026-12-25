"""Pinned KDA packed Decode boundary and independent semantic topology manifest."""

from typing import Any, Literal

from model2hardware.access_regions import BoundaryAccess, RegionMember, VerifiedAccessRegion
from model2hardware.checkpoint import Checkpoint
from model2hardware.contracts import SourceFile, WorkloadIR
from model2hardware.conv_access import CONDITIONS, convolution_region
from model2hardware.runtime_profile import RuntimeBaseline
from model2hardware.snapshots import RUNTIME_CONV, RUNTIME_RECURRENCE


def _members(attn: str, h: int, d: int) -> tuple[RegionMember, ...]:
    """Explicit mathematical-path manifest; never infer eligibility from labels."""
    root = attn + ".recurrence"
    shape, reduced, state = (1, 1, h, d), (1, 1, h, 1), (1, h, d, d)
    members = []

    def add(name: str, operator: str, inputs: tuple[str, ...], dims: tuple[int, ...]) -> None:
        key = root + "." + name
        parent = key.rsplit(".", 1)[0]
        members.append(RegionMember(key, parent, operator, inputs, key + ".out", dims))

    def out(name: str) -> str:
        return root + "." + name + ".out"

    for channel in ("q", "k"):
        prefix = channel + "_l2."
        add(prefix + "cast", "cast", (attn + f".convolution.{channel}.out",), shape)
        add(prefix + "square", "multiply", (out(prefix + "cast"),), shape)
        add(prefix + "reduce", "reduce_sum", (out(prefix + "square"),), reduced)
        add(prefix + "epsilon", "add_scalar", (out(prefix + "reduce"),), reduced)
        add(prefix + "rsqrt", "rsqrt", (out(prefix + "epsilon"),), reduced)
        add(prefix + "normalize", "multiply", (out(prefix + "cast"), out(prefix + "rsqrt")), shape)
    add("q_scale", "scale", (out("q_l2.normalize"),), shape)
    add("gate_bias", "add", (attn + ".gate_heads.out", root + ".dt_bias"), shape)
    add("a_exp", "exp", (root + ".A_log",), (h,))
    add("a_broadcast", "reshape", (out("a_exp"),), reduced)
    add("gate_product", "multiply", (out("a_broadcast"), out("gate_bias")), shape)
    add("gate_sigmoid", "sigmoid", (out("gate_product"),), shape)
    add("gate_lower_bound", "scale", (out("gate_sigmoid"),), shape)
    add("decay", "exp", (out("gate_lower_bound"),), shape)
    add("beta_sigmoid", "sigmoid", (attn + ".b_proj.out",), (1, 1, h))
    add("beta_heads", "reshape", (out("beta_sigmoid"),), reduced)
    add("state_float", "cast", (attn + ".recurrent.before",), state)
    add("decay_keys", "reshape", (out("decay"),), (1, h, 1, d))
    add("state_decay", "multiply", (out("state_float"), out("decay_keys")), state)
    add("prediction", "state_matvec", (out("state_decay"), out("k_l2.normalize")), shape)
    add("error", "subtract", (attn + ".convolution.v.out", out("prediction")), shape)
    add("delta", "multiply", (out("error"), out("beta_heads")), shape)
    add("outer", "outer_product", (out("delta"), out("k_l2.normalize")), state)
    add("update", "add", (out("state_decay"), out("outer")), state)
    add("readout", "state_matvec", (out("update"), out("q_scale")), shape)
    add("cast_back", "cast", (out("readout"),), shape)
    members.append(
        RegionMember(
            attn + ".recurrent_write",
            attn,
            "state_write",
            (out("update"),),
            attn + ".recurrent_write.out",
            state,
        )
    )
    return tuple(members)


def kda_access_regions(
    ir: WorkloadIR,
    config: dict[str, Any],
    checkpoint: Checkpoint,
    profile: RuntimeBaseline,
    runtime_files: list[SourceFile],
) -> tuple[VerifiedAccessRegion, ...]:
    profile.validate()
    linear = config["linear_attn_config"]
    h, d = linear["num_heads"], linear["head_dim"]
    if any(type(x) is not int or x <= 0 for x in (h, d)) or linear["gate_lower_bound"] >= 0:
        raise ValueError("unsupported KDA recurrence dimensions/gate branch")
    phases = [n.id for n in ir.nodes if n.kind == "phase"]
    if len(phases) != 1:
        raise ValueError("KDA fusion requires one Decode phase")
    files = {f.path: f for f in runtime_files}
    if RUNTIME_RECURRENCE not in files:
        raise ValueError("missing verified KDA recurrence source")
    source = files[RUNTIME_RECURRENCE]
    if profile.is_conv:
        from model2hardware.conv_proof import verify_producers

        if RUNTIME_CONV not in files:
            raise ValueError("missing convolution source")
        from model2hardware.runtime_profile import MergeProfile

        if isinstance(profile.activation, MergeProfile):
            verify_producers(ir, phases[0], config, checkpoint, merge=True)
        else:
            verify_producers(ir, phases[0], config, checkpoint)
    tensors = {t.id: t for t in ir.tensors}
    storages = {s.id: s for s in ir.storages}
    regions = []
    for layer in sorted(linear["kda_layers"]):
        attn = phases[0] + f".layer.{layer - 1:03d}.attention"
        root = attn + ".recurrence"
        if profile.is_conv:
            regions.append(
                convolution_region(
                    attn,
                    layer - 1,
                    h,
                    d,
                    linear["short_conv_kernel_size"],
                    checkpoint,
                    tensors,
                    profile.sha256,
                    files[RUNTIME_CONV],
                )
            )
        shape = [1, 1, h, d]
        expected_shapes = {
            **{attn + f".convolution.{c}.out": shape for c in "qkv"},
            attn + ".gate_heads.out": shape,
            attn + ".b_proj.out": [1, 1, h],
            root + ".A_log": [h],
            root + ".dt_bias": [h, d],
            attn + ".recurrent.before": [1, h, d, d],
            attn + ".recurrent_write.out": [1, h, d, d],
        }
        if any(
            tid not in tensors or tensors[tid].shape.value != dims
            for tid, dims in expected_shapes.items()
        ):
            raise ValueError("KDA boundary tensor shape differs from verified configuration")
        before, after = tensors[attn + ".recurrent.before"], tensors[attn + ".recurrent_write.out"]
        if (
            before.role != "state_input"
            or after.role != "state_output"
            or before.storage_id != after.storage_id
            or storages[before.storage_id].category != "persistent_state"
            or any(
                t.storage_dtype.value != "FP32" or t.stored_shape.value != [h, d, d]
                for t in (before, after)
            )
        ):
            raise ValueError("KDA boundary requires verified FP32 state alias/layout")
        widths: dict[str, int | None] = {}
        parameter_evidence = []
        for name in ("A_log", "dt_bias"):
            tensor = tensors[root + "." + name]
            if tensor.role != "weight" or tensor.producer is not None:
                raise ValueError("KDA boundary parameter role/producer conflict")
            entry = checkpoint.entries.get(
                f"language_model.model.layers.{layer - 1}.self_attn.{name}"
            )
            if entry is None:
                widths[name] = None
            elif (
                entry.dtype != "F32"
                or len(entry.shape) != 1
                or (entry.shape[0] < h if name == "A_log" else entry.shape[0] != h * d)
                or tensors[root + "." + name].storage_dtype.value != "FP32"
            ):
                raise ValueError("KDA boundary parameter header/binding conflict")
            else:
                widths[name] = 4
                receipt = checkpoint.files[entry.header]
                parameter_evidence.append(
                    f"{name}: {receipt.url} SHA-256={receipt.sha256}；"
                    "读取仅计逻辑参数，不含 checkpoint 填充尾部。"
                )
        accesses: list[BoundaryAccess] = []

        def access(
            buffer: str,
            direction: Literal["read", "write"],
            start: int,
            count: int,
            owner: str,
            tensor: str | None,
            width: int | None,
            reason: str | None,
            *,
            target: list[BoundaryAccess] = accesses,
            prefix: str = attn,
        ) -> None:
            target.append(
                BoundaryAccess(
                    buffer,
                    direction,
                    start,
                    count,
                    prefix + "." + owner,
                    prefix + "." + tensor if tensor else None,
                    width,
                    reason,
                )
            )

        activation_unknown = "Q05: 实际边界存储宽度未核验，通用 BF16/中间 FP32 不作为证据"
        for i, (channel, owner) in enumerate(
            (("q", "q_l2.cast"), ("k", "k_l2.cast"), ("v", "error"))
        ):
            access(
                "packed_qkv",
                "read",
                i * h * d,
                h * d,
                "recurrence." + owner,
                f"convolution.{channel}.out",
                2 if profile.is_conv else None,
                None if profile.is_conv else activation_unknown,
            )
        access(
            "raw_g",
            "read",
            0,
            h * d,
            "recurrence.gate_bias",
            "gate_heads.out",
            None,
            activation_unknown,
        )
        access(
            "raw_beta",
            "read",
            0,
            h,
            "recurrence.beta_sigmoid",
            "b_proj.out",
            None,
            activation_unknown,
        )
        for name, count, owner in (("A_log", h, "a_exp"), ("dt_bias", h * d, "gate_bias")):
            width = widths[name]
            access(
                name,
                "read",
                0,
                count,
                "recurrence." + owner,
                "recurrence." + name,
                width,
                None if width else "checkpoint 参数头部缺失；不采信已有容量或补造参数读取",
            )
        access("state", "read", 0, h * d * d, "recurrence.state_float", "recurrent.before", 4, None)
        access(
            "state_indices",
            "read",
            0,
            1,
            "recurrence.state_float",
            None,
            4 if profile.is_conv else None,
            None
            if profile.is_conv
            else "Q03: 普通 Decode state_indices 存储宽度未核验；to(int64) 不是存储证据",
        )
        access(
            "out",
            "write",
            0,
            h * d,
            "recurrence.cast_back",
            "recurrence.cast_back.out",
            None,
            activation_unknown,
        )
        access("state", "write", 0, h * d * d, "recurrent_write", "recurrent_write.out", 4, None)
        regions.append(
            VerifiedAccessRegion(
                id=attn
                + (
                    ".runtime.packed_recurrence.v2"
                    if profile.is_conv
                    else ".runtime.packed_recurrence.v1"
                ),
                kind="paired_recurrence" if profile.is_conv else "recurrence",
                root=root,
                sibling=attn + ".recurrent_write",
                members=_members(attn, h, d),
                accesses=tuple(accesses),
                replaced_plan_ids=(root + ".a_exp", root + ".gate_bias"),
                profile_sha256=profile.sha256,
                source_url=source.url,
                source_sha256=source.sha256,
                source_symbol=(
                    "fused_recurrent_kda_packed_decode / fused_recurrent_kda_packed_decode_kernel"
                ),
                parameter_evidence=((CONDITIONS,) if profile.is_conv else ())
                + tuple(parameter_evidence),
            )
        )
    return tuple(regions)
