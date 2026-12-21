"""Pinned F02 case definitions and evidence. Never read generated audit reports."""

from pathlib import Path
from typing import Any

from model2hardware.checkpoint import unique_json
from model2hardware.runtime_profile import CONV_PROFILE_ID, CONV_SETTINGS
from model2hardware.snapshots import MANIFEST_SHA256, _read_verified
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

CASES = Path("evals/m2/kimi3_conv_conditions.json")
CASES_SHA256 = "18e661dc6aecd77ef46e62d73c6cb9a2876af6f20761c1a8e2438c2ca924c088"


def case_definitions() -> dict[str, Any]:
    cases = unique_json(_read_verified(CASES, CASES_SHA256, 16 * 1024))
    if not isinstance(cases, dict) or any(
        cases[k] != v
        for k, v in {
            "profile_id": CONV_PROFILE_ID,
            "model_commit": MODEL_COMMIT,
            "runtime_commit": RUNTIME_COMMIT,
            "activation_case": CONV_SETTINGS["activation_case"],
            "index_case": CONV_SETTINGS["index_case"],
        }.items()
    ):
        raise ValueError("F02 case identity mismatch")
    return cases


def verify_case_sources(root: Path, manifest: Path) -> None:
    """Check the fixed M0 manifest and supplemental receipts before building v2."""
    cases = case_definitions()
    _read_verified(manifest, MANIFEST_SHA256, 1024 * 1024)
    checked: dict[Path, tuple[str, int]] = {}
    linear_sources: dict[str, bytes] = {}
    for name, digest in cases["receipts"].items():
        receipt = unique_json(_read_verified(Path(name), digest, 128 * 1024))
        commit = receipt.get("commit", receipt.get("runtime_commit"))
        framework = "pytorch" if name == "evals/m2/torch_linear_sources.json" else "vllm"
        expected = cases["torch_commit"] if framework == "pytorch" else RUNTIME_COMMIT
        if commit != expected:
            raise ValueError("F02 supplemental source revision mismatch")
        for record in receipt["files"]:
            path = root / "runtimes" / framework / commit / record["path"]
            key = (record["sha256"], record["bytes"])
            if path in checked:
                if checked[path] != key:
                    raise ValueError("F02 conflicting source records")
                continue
            if not 0 < key[1] <= 1024 * 1024:
                raise ValueError("F02 source size mismatch")
            raw = _read_verified(path, *key)
            if len(raw) != key[1]:
                raise ValueError("F02 source size mismatch")
            if path.name in {"cuda.txt", "skinny_gemm_plans.py"}:
                linear_sources[path.name] = raw
            checked[path] = key

    from model2hardware.linear_path_analysis import plan_shapes

    if b"torch==2.14.0" not in linear_sources.get("cuda.txt", b"").splitlines():
        raise ValueError("F02 CUDA dependency mismatch")
    shapes = plan_shapes(linear_sources.get("skinny_gemm_plans.py", b"").decode())
    if {(7168, 3584), (3584, 7168)}.intersection(shapes):
        raise ValueError("F02 latent projection no longer takes ordinary linear")
