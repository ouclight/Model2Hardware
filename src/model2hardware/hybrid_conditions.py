"""F06-I01 conditions, checked after the inherited v5 evidence chain."""

from pathlib import Path

from model2hardware.checkpoint import unique_json
from model2hardware.runtime_profile import (
    HYBRID_CASES,
    HYBRID_PROFILE_ID,
    HYBRID_PROFILE_SHA256,
    WEIGHTS_PROFILE,
    WEIGHTS_PROFILE_SHA256,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT
from model2hardware.weight_conditions import WEIGHTS_MANIFEST_SHA256, verify_runtime_receipts

HYBRID_MANIFEST = Path("evals/m2/kimi3_hybrid_conditions.json")
HYBRID_MANIFEST_SHA256 = "b4b433369016c0d2d50d90ab11d95a567a3620f9942e80223664059c30b7e451"


def verify_hybrid_conditions(root: Path) -> list[str]:
    case = unique_json(_read_verified(HYBRID_MANIFEST, HYBRID_MANIFEST_SHA256, 16384))
    expected = {
        "profile_id": HYBRID_PROFILE_ID,
        "profile_sha256": HYBRID_PROFILE_SHA256,
        "base_profile_sha256": WEIGHTS_PROFILE_SHA256,
        "base_conditions_sha256": WEIGHTS_MANIFEST_SHA256,
        "model_commit": MODEL_COMMIT,
        "runtime_commit": RUNTIME_COMMIT,
        **HYBRID_CASES,
    }
    if not isinstance(case, dict) or any(case.get(k) != v for k, v in expected.items()):
        raise ValueError("F06 case identity mismatch")
    _read_verified(WEIGHTS_PROFILE, WEIGHTS_PROFILE_SHA256, 16384)
    verify_runtime_receipts(root, case["receipts"])
    return [
        f"{HYBRID_MANIFEST} SHA-256={HYBRID_MANIFEST_SHA256}",
        *(f"{path} SHA-256={sha}" for path, sha in case["receipts"].items()),
        *case["conditions"],
    ]
