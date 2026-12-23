"""F04-I01 case identity and offline verification, independent of generated reports."""

from pathlib import Path
from typing import Any

from model2hardware.checkpoint import unique_json
from model2hardware.conv_conditions import case_definitions
from model2hardware.mla_conditions import MLA_CASES_SHA256
from model2hardware.runtime_profile import (
    MLA_PROFILE,
    MLA_PROFILE_SHA256,
    SEMANTICS_CASES,
    SEMANTICS_PROFILE_ID,
    SEMANTICS_PROFILE_SHA256,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

SEMANTICS_MANIFEST = Path("evals/m2/kimi3_semantics_conditions.json")
SEMANTICS_MANIFEST_SHA256 = "8988c930c7957ef9edf7a8235777af8768563ff6977718a9fcf170c48799c08a"


def verify_semantics_conditions(root: Path) -> dict[str, Any]:
    """Verify the selected overlay after the scenario has verified its MLA base."""
    case = unique_json(_read_verified(SEMANTICS_MANIFEST, SEMANTICS_MANIFEST_SHA256, 16384))
    expected = {
        "profile_id": SEMANTICS_PROFILE_ID,
        "profile_sha256": SEMANTICS_PROFILE_SHA256,
        "model_commit": MODEL_COMMIT,
        "runtime_commit": RUNTIME_COMMIT,
        "base_profile_sha256": MLA_PROFILE_SHA256,
        "base_conditions_sha256": MLA_CASES_SHA256,
        **SEMANTICS_CASES,
    }
    if not isinstance(case, dict) or any(case.get(k) != v for k, v in expected.items()):
        raise ValueError("F04 case identity mismatch")
    _read_verified(MLA_PROFILE, MLA_PROFILE_SHA256, 16384)
    torch = case_definitions()["torch_commit"]
    pin = f"runtimes/pytorch/{torch}/.ci/docker/ci_commit_pins/triton.txt"
    triton = case["triton_reference_commit"]
    for name, digest in case["receipts"].items():
        receipt = unique_json(_read_verified(Path(name), digest, 128 * 1024))
        if name == "evals/m2/output_dependencies.json":
            base = root
            if {r["path"] for r in receipt["files"]} != {
                pin,
                f"runtimes/triton/{triton}/LICENSE",
                f"runtimes/triton/{triton}/python/triton/language/standard.py",
            }:
                raise ValueError("F04 dependency identity mismatch")
        else:
            framework, commit = (
                ("pytorch", torch)
                if name == "evals/m2/torch_linear_sources.json"
                else ("vllm", RUNTIME_COMMIT)
            )
            if receipt.get("commit", receipt.get("runtime_commit")) != commit:
                raise ValueError("F04 source revision mismatch")
            base = root / "runtimes" / framework / commit
        for record in receipt["files"]:
            raw = _read_verified(base / record["path"], record["sha256"], record["bytes"])
            if len(raw) != record["bytes"]:
                raise ValueError("F04 source size mismatch")
            if record["path"] == pin and raw.decode().strip() != triton:
                raise ValueError("F04 Triton reference mismatch")
    return case
