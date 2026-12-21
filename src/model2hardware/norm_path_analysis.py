"""F01 RMSNorm eager candidate envelope; never infer execution from fake metadata."""

from pathlib import Path
from typing import Any

from model2hardware.dispatch_sources import run as dispatch_sources
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified
from model2hardware.tail_sources import run as tail_sources

PROOFS = (
    ("native_and_fake", "vllm/ir/op.py", 200, 238),
    ("eager_dispatch", "vllm/ir/op.py", 300, 365),
    ("priority_filter", "vllm/ir/op.py", 382, 419),
    ("schema_not_dtype", "vllm/ir/op.py", 551, 558),
    ("argument_predicate", "vllm/ir/op.py", 617, 626),
    ("native_storage", "vllm/ir/ops/layernorm.py", 9, 21),
    ("c_predicate_and_storage", "vllm/kernels/vllm_c.py", 15, 44),
    ("oink_external", "vllm/kernels/oink_ops.py", 18, 88),
)


def norm_envelope(
    *,
    input_dtype: str | None,
    priority: tuple[str, ...],
    c_supported: bool | None,
    c_args: bool | None,
    oink_supported: bool | None,
    oink_args: bool | None,
    eager_no_overrides: bool | None,
) -> dict[str, Any]:
    """Possible eager providers under explicit registered-builtin premises.

    None denotes an unknown predicate, not False. The envelope does not select a
    provider or prove a successful call. Compiled execution stays unproven.
    """
    if input_dtype not in {None, "BF16"}:
        raise ValueError("Only BF16 storage reviewed")
    if not isinstance(priority, tuple) or any(
        p not in {"native", "vllm_c", "oink"} for p in priority
    ):
        raise ValueError("Only registered built-in priorities reviewed")
    for flag in (c_supported, c_args, oink_supported, oink_args, eager_no_overrides):
        if flag is not None and type(flag) is not bool:
            raise ValueError("Explicit bool or unknown required")
    gates = {"vllm_c": (c_supported, c_args), "oink": (oink_supported, oink_args)}
    candidates = []
    # Native is always supported, accepts all args and truncates later priority.
    # If no listed implementation certainly accepts, native fallback is appended.
    for provider in (*priority, "native"):
        if provider == "native":
            if provider not in candidates:
                candidates.append(provider)
            break
        supported, args = gates[provider]
        if supported is False or args is False:
            continue
        if provider not in candidates:
            candidates.append(provider)
        if supported is True and args is True:
            break
    common_dtype = (
        input_dtype
        if eager_no_overrides is True and all(p in {"native", "vllm_c"} for p in candidates)
        else None
    )
    return {
        "priority_premise": list(priority),
        "input_dtype_premise": input_dtype,
        "premises": {
            "c_supported": c_supported,
            "c_args": c_args,
            "oink_supported": oink_supported,
            "oink_args": oink_args,
            "eager_no_overrides": eager_no_overrides,
            "listed_builtin_providers_registered": True,
            "successful_call": True,
        },
        "possible_eager_providers_under_premises": candidates,
        "common_output_storage_dtype_under_premises": common_dtype,
        "compiled_output_storage_dtype": None,
        "accumulation_dtype": None,
        "selected": False,
        "execution_verified": False,
    }


def audit_norm_path(root: Path = Path("sources")) -> dict[str, Any]:
    receipts = [tail_sources(root), dispatch_sources(root)]
    records = {r["path"]: r for receipt in receipts for r in receipt["files"]}
    evidence = {}
    for key, path, first, last in PROOFS:
        record = records[path]
        raw = _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / path,
            record["sha256"],
            record["bytes"],
        )
        if not 1 <= first <= last <= len(raw.splitlines()):
            raise ValueError("Invalid Norm evidence range")
        evidence[key] = {**record, "lines": [first, last]}
    cases = []
    for priority in (("vllm_c", "native"), ("oink", "vllm_c", "native")):
        for eager in (True, False, None):
            cases.append(
                norm_envelope(
                    input_dtype="BF16",
                    priority=priority,
                    c_supported=True,
                    c_args=None,
                    oink_supported=None,
                    oink_args=None,
                    eager_no_overrides=eager,
                )
            )
    return {
        "purpose": "developer_f01_norm_path_audit",
        "report_version": "m2-f01-norm-1",
        "runtime_commit": RUNTIME_COMMIT,
        "source_receipts": receipts,
        "evidence": evidence,
        "cases": cases,
        "conclusions": [
            "Successful eager native/vllm_c calls share input storage dtype; "
            "exact choice unnecessary",
            "vllm_c accepts no variance_size override and absent or input-matching weight dtype",
            "Unknown support/argument predicates retain possible earlier providers",
            "Reachable OINK prevents a common output proof; native fallback alone is insufficient",
            "Fake defaults to native independently of execution dispatch and can be overridden",
            "Matching Tensor schemas do not prove provider output storage dtype",
            "Compiler.is_compiling guards logging here, not a forced native implementation",
        ],
        "remaining": [
            "Actual compilation lowering/replacement and effective runtime priority",
            "Necessary expert admission and external helpers",
            "Per-layer input premises and reviewed profile condition expression",
        ],
        "default_moe_output_dtype": None,
        "f01_complete": False,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
