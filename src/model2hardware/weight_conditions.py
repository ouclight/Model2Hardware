"""F05-I01 overlay. Scenario construction verifies the inherited v4 chain first."""

from pathlib import Path
from typing import Any

from model2hardware.checkpoint import unique_json
from model2hardware.runtime_profile import (
    SEMANTICS_PROFILE,
    SEMANTICS_PROFILE_SHA256,
    WEIGHTS_CASES,
    WEIGHTS_PROFILE_ID,
    WEIGHTS_PROFILE_SHA256,
)
from model2hardware.semantics_conditions import SEMANTICS_MANIFEST_SHA256
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

WEIGHTS_MANIFEST = Path("evals/m2/kimi3_weight_conditions.json")
WEIGHTS_MANIFEST_SHA256 = "8ac9e3e17fbe91e06c7655278a8bf151ed17ac0f5e4dbbfad26403afcac30c9f"


def verify_weight_conditions(root: Path) -> dict[str, Any]:
    case = unique_json(_read_verified(WEIGHTS_MANIFEST, WEIGHTS_MANIFEST_SHA256, 16384))
    expected = {
        "profile_id": WEIGHTS_PROFILE_ID,
        "profile_sha256": WEIGHTS_PROFILE_SHA256,
        "base_profile_sha256": SEMANTICS_PROFILE_SHA256,
        "base_conditions_sha256": SEMANTICS_MANIFEST_SHA256,
        "model_commit": MODEL_COMMIT,
        "runtime_commit": RUNTIME_COMMIT,
        **WEIGHTS_CASES,
    }
    if not isinstance(case, dict) or any(case.get(k) != v for k, v in expected.items()):
        raise ValueError("F05 case identity mismatch")
    _read_verified(SEMANTICS_PROFILE, SEMANTICS_PROFILE_SHA256, 16384)
    verify_runtime_receipts(root, case["receipts"])
    return case


def verify_runtime_receipts(root: Path, receipts: dict[str, str]) -> None:
    """Read only paths from a previously hash-verified condition manifest."""
    base = root / "runtimes" / "vllm" / RUNTIME_COMMIT
    for name, digest in receipts.items():
        receipt = unique_json(_read_verified(Path(name), digest, 128 * 1024))
        if receipt.get("commit") != RUNTIME_COMMIT:
            raise ValueError("runtime source revision mismatch")
        for record in receipt["files"]:
            raw = _read_verified(base / record["path"], record["sha256"], record["bytes"])
            if len(raw) != record["bytes"]:
                raise ValueError("runtime source size mismatch")
