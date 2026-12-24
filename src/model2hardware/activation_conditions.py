"""F07-I01 evidence overlay. Only reached after the complete v6 chain."""

from pathlib import Path

from model2hardware.checkpoint import unique_json
from model2hardware.hybrid_conditions import HYBRID_MANIFEST_SHA256
from model2hardware.runtime_profile import (
    ACTIVATION_ACCESS_CASE,
    ACTIVATION_PROFILES,
    HYBRID_PROFILE,
    HYBRID_PROFILE_SHA256,
)
from model2hardware.snapshots import (
    DEFAULT_MANIFEST,
    MANIFEST_SHA256,
    _manifest_records,
    _read_verified,
)
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

ACTIVATION_MANIFEST = Path("evals/m2/kimi3_activation_access_conditions.json")
ACTIVATION_MANIFEST_SHA256 = "024564c7701c3fa293504a583dbc0f5400993a0d8eea14f55d1933e42777708a"


def verify_activation_conditions(root: Path) -> list[str]:
    case = unique_json(_read_verified(ACTIVATION_MANIFEST, ACTIVATION_MANIFEST_SHA256, 16384))
    expected = dict(
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        base_profile_sha256=HYBRID_PROFILE_SHA256,
        base_conditions_sha256=HYBRID_MANIFEST_SHA256,
        activation_access_case=ACTIVATION_ACCESS_CASE,
        profiles={
            p.mode: dict(profile_id=p.profile_id, profile_sha256=p.digest, plan=p.plan)
            for p in ACTIVATION_PROFILES.values()
        },
    )
    if not isinstance(case, dict) or any(case.get(k) != v for k, v in expected.items()):
        raise ValueError("F07 case identity mismatch")
    _read_verified(HYBRID_PROFILE, HYBRID_PROFILE_SHA256, 16384)
    receipts = case["receipts"]
    if receipts[str(DEFAULT_MANIFEST)] != MANIFEST_SHA256:
        raise ValueError("unexpected F07 snapshot manifest")
    _, original = _manifest_records(DEFAULT_MANIFEST)
    records = {
        k.removeprefix("runtime/"): (r["sha256"], r["bytes"])
        for k, r in original.items()
        if k.startswith("runtime/")
    }
    required = set(case["proofs"])
    for path, digest in receipts.items():
        if path == str(DEFAULT_MANIFEST):
            continue
        receipt = unique_json(_read_verified(Path(path), digest, 128 * 1024))
        if receipt.get("commit", receipt.get("runtime_commit")) != RUNTIME_COMMIT:
            raise ValueError("F07 source revision mismatch")
        for r in receipt["files"]:
            name = r["path"]
            identity = (r["sha256"], r["bytes"])
            if records.setdefault(name, identity) != identity:
                raise ValueError("conflicting F07 source identity")
            required.add(name)
    base = root / "runtimes/vllm" / RUNTIME_COMMIT
    for name in sorted(required):
        if name not in records:
            raise ValueError("missing F07 source record")
        sha, size = records[name]
        raw = _read_verified(base / name, sha, size)
        if len(raw) != size:
            raise ValueError("F07 source size mismatch")
        if name in case["proofs"]:
            lines = len(raw.splitlines())
            for ranges in case["proofs"][name].values():
                if not ranges or any(not 1 <= start <= end <= lines for start, end in ranges):
                    raise ValueError("invalid F07 proof range")
    return [
        f"{ACTIVATION_MANIFEST} SHA-256={ACTIVATION_MANIFEST_SHA256}",
        *(f"{path} SHA-256={digest}" for path, digest in receipts.items()),
        *case["conditions"],
    ]
