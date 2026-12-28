"""F08-I01 opt-in evidence, after the complete v7 activation chain."""

from pathlib import Path

from model2hardware.activation_conditions import ACTIVATION_MANIFEST_SHA256
from model2hardware.checkpoint import unique_json
from model2hardware.runtime_profile import (
    ACTIVATION_PROFILES,
    COUNTS_CASE,
    COUNTS_PROFILES,
    CountsProfile,
)
from model2hardware.snapshots import _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT
from model2hardware.weight_conditions import verify_runtime_receipts

COUNTS_MANIFEST = Path("evals/m2/kimi3_counts_conditions.json")
COUNTS_MANIFEST_SHA256 = "e812bc9005739072d4673a85eb890aded2b9608efcbe445b5cfe74a45e6aff81"


def verify_counts_conditions(root: Path, selected: CountsProfile) -> list[str]:
    case = unique_json(_read_verified(COUNTS_MANIFEST, COUNTS_MANIFEST_SHA256, 16384))
    parents = {p.mode: p for p in ACTIVATION_PROFILES.values()}
    expected = dict(
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        base_conditions_sha256=ACTIVATION_MANIFEST_SHA256,
        operator_count_case=COUNTS_CASE,
        profiles={
            p.mode: dict(
                profile_id=p.profile_id,
                profile_sha256=p.digest,
                plan=p.plan,
                base_profile_id=parents[p.mode].profile_id,
                base_profile_sha256=parents[p.mode].digest,
                base_plan=parents[p.mode].plan,
            )
            for p in COUNTS_PROFILES.values()
        },
    )
    if (
        not isinstance(case, dict)
        or COUNTS_PROFILES.get(selected.profile_id) != selected
        or any(case.get(k) != v for k, v in expected.items())
    ):
        raise ValueError("F08 case identity mismatch")
    for mode, parent in parents.items():
        _read_verified(Path(f"evals/m2/kimi3_runtime_activation_{mode}.json"), parent.digest, 16384)
    verify_runtime_receipts(root, case["receipts"])
    parent = parents[selected.mode]
    return [
        f"{COUNTS_MANIFEST} SHA-256={COUNTS_MANIFEST_SHA256}",
        f"{parent.profile_id} SHA-256={parent.digest}",
        *(f"{path} SHA-256={digest}" for path, digest in case["receipts"].items()),
        *case["conditions"],
    ]
