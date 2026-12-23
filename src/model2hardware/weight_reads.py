"""F05-I04: single-token logical weight slices, separate from physical transactions."""

from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from model2hardware.contracts import Evidence, Metric, Storage
from model2hardware.expert_parameters import EXPERTS, TOPK
from model2hardware.parameter_layout import KNOWN
from model2hardware.runtime_profile import WEIGHTS_SPEC
from model2hardware.weight_conditions import WEIGHTS_MANIFEST_SHA256

if TYPE_CHECKING:
    from model2hardware.resource_analysis import AccessPlan

FORMULA_VERSION = "m2-resource-11-weight-reads"
FORMULA = WEIGHTS_SPEC + "#4-每步逻辑读取"


@dataclass(frozen=True)
class WeightRead:
    family: str
    storage: str
    payload: int
    scale_storage: str | None = None
    scale: int = 0

    @property
    def total(self) -> int:
        return self.payload + self.scale


def register(reads: dict[str, WeightRead], owner: str, entry: WeightRead) -> None:
    if (
        owner in reads
        or entry.payload <= 0
        or entry.scale < 0
        or (entry.scale_storage is None) != (entry.scale == 0)
        or entry.scale_storage == entry.storage
    ):
        raise ValueError("duplicate or invalid weight read: " + owner)
    reads[owner] = entry


def add_expert_reads(
    reads: dict[str, WeightRead],
    phase: str,
    stores: dict[str, Storage],
    extras: dict[str, set[str]],
) -> None:
    """Account for both packed and scale, partition w13 by logical role once."""
    for i in range(1, 93):
        root = f"{phase}.layer.{i:03d}.ffn.selected_experts."
        for group, roles in (("w13", ("gate", "up")), ("w2", ("down",))):
            packed = root + group + "_weight.storage"
            scale = root + group + "_weight_scale.storage"
            shares = []
            for sid in (packed, scale):
                store = stores.get(sid)
                if store is None or store.category != "weight" or store.capacity.status != "known":
                    raise ValueError("missing expert read storage: " + sid)
                size = store.capacity.value
                divisor = EXPERTS * len(roles)
                if type(size) is not int or size <= 0 or size % divisor:
                    raise ValueError("invalid expert partition")
                shares.append(size // divisor * TOPK)
            if shares[0] != 16 * shares[1]:
                raise ValueError("invalid MXFP4 packed/scale ratio")
            for role in roles:
                owner = root + role + "_gather"
                if extras.get(owner) != {scale}:
                    raise ValueError("incorrect expert scale owner")
                register(reads, owner, WeightRead("expert", packed, shares[0], scale, shares[1]))


def check_coverage(reads: dict[str, WeightRead], stores: dict[str, Storage]) -> None:
    """Every resident parameter except zero copies and unused first-layer weights is covered."""
    totals: Counter[str] = Counter()
    for entry in reads.values():
        totals[entry.storage] += entry.payload
        if entry.scale_storage:
            totals[entry.scale_storage] += entry.scale
    expected = {}
    for sid, s in stores.items():
        if s.category != "weight":
            continue
        size = s.capacity.value
        if type(size) is not int:
            raise ValueError("unknown base weight")
        if not size or sid.startswith("language_model.model.layers.0.self_attention_res_"):
            continue
        if ".selected_experts." in sid:
            size = size // EXPERTS * TOPK
        elif sid.endswith(".embedding.weight.storage"):
            size = size // 163840
        expected[sid] = size
    if (
        dict(totals) != expected
        or len(reads) != 2620
        or sum(r.family in KNOWN for r in reads.values()) != 347
    ):
        raise ValueError("weight slice coverage mismatch")


def resolve(
    owner: str,
    entry: WeightRead,
    read: Metric,
    write: Metric,
    plan: "AccessPlan | None",
    regional: bool,
) -> Metric:
    """Verify inherited credits, then fill only the unresolved weight contribution."""
    family = entry.family
    amount = entry.total
    if family in KNOWN:
        activation = 0
        if family == "kv_b_proj":
            activation = {"q_absorb": 24576, "v_expand": 98304}[owner.rsplit(".", 1)[-1]]
        if family == "dt_bias":
            matches = read.status == "incomplete" and read.known_subtotal == amount
        else:
            matches = read.status == "known" and read.value == amount + activation
        if not matches:
            raise ValueError("existing weight credit mismatch: " + owner)
        return read

    note = f"{entry.storage}，必要权重读 {amount} B。"
    unknown = "其余输入及物化读取未核验。"
    if family == "kda_norm":
        if (
            not regional
            or plan is not None
            or read.status != "known"
            or read.value != amount
            or write.value != 0
        ):
            raise ValueError("invalid gated Norm read")
        note += "融合区域共享 128 个 BF16 参数，跨头只读一次。"
        unknown = ""
    elif family == "lm_head" or owner.endswith(".output.final_norm.affine"):
        head = family == "lm_head"
        phase = owner.removesuffix(".lm_head.projection" if head else ".output.final_norm.affine")
        norm = phase + ".output.final_norm."
        prior = 14336 if head else 0
        expected = (
            [(norm + "affine.out", prior), (owner + ".weight", None)]
            if head
            else [(norm + "weight", None), (norm + "normalize.out", None)]
        )
        if (
            regional
            or plan is None
            or [(a.tensor_id, a.bytes) for a in plan.reads] != expected
            or read.status != "incomplete"
            or read.known_subtotal != prior
            or write.value != (327680 if head else 14336)
        ):
            raise ValueError("invalid output read plan")
        amount += prior
        if head:
            note += "另保留输入激活 14336 B，完整词表投影。"
            unknown = ""
        else:
            unknown = "最终 Norm 内部读取未知。"
    else:
        if plan is not None or regional or read.status != "unknown" or write.status != "unknown":
            raise ValueError("unexpected prior access: " + owner)
        if family == "embedding":
            note += "单个有效 token 查表一行。"
            unknown = "输入索引读取未知。"
        elif family == "expert":
            note += (
                f"动态选中 {TOPK}/{EXPERTS}，本逻辑矩阵 packed {entry.payload} B，"
                f"scale {entry.scale_storage} {entry.scale} B。"
            )
            unknown = "索引、解包及 gather 物化读取未知。"
    return Metric(
        unit="B",
        status="incomplete" if unknown else "known",
        value=None if unknown else amount,
        known_subtotal=amount if unknown else None,
        reason=note + unknown if unknown else None,
        formula_ref=FORMULA,
        evidence=Evidence(
            status="conditional",
            reference=FORMULA,
            explanation=note + unknown,
            assumptions=[
                f"F05 条件 SHA-256={WEIGHTS_MANIFEST_SHA256}",
                "单步每个必要片段一次，不含分块重载或物理 HBM 事务。",
            ],
        ),
    )
