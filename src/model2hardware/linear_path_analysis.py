"""F01 ordinary latent projections: fixed plan exclusion and native output contract."""

import ast
from pathlib import Path
from typing import Any

from model2hardware.linear_path_sources import run as linear_sources
from model2hardware.precision_chain import audit_precision_chain, chain_case
from model2hardware.snapshots import RUNTIME_COMMIT, _read_verified, load_kimi3_sources
from model2hardware.torch_linear_sources import COMMIT
from model2hardware.torch_linear_sources import run as torch_sources


def plan_shapes(text: str) -> list[tuple[int, int]]:
    """Extract literal keys, never instantiate configs or import upstream code."""
    assignments = [
        n
        for n in ast.parse(text).body
        if isinstance(n, ast.AnnAssign)
        and isinstance(n.target, ast.Name)
        and n.target.id == "SM121_SKINNY_GEMM_PLANS"
    ]
    if len(assignments) != 1 or not isinstance(assignments[0].value, ast.Dict):
        raise ValueError("Unexpected pinned plan structure")
    keys = [ast.literal_eval(k) for k in assignments[0].value.keys if k is not None]
    if any(
        not isinstance(k, tuple) or len(k) != 2 or any(type(v) is not int or v <= 0 for v in k)
        for k in keys
    ):
        raise ValueError("Invalid weight shape")
    return sorted(keys)


def native_linear_case(
    dtype: str | None, *, matching_weight: bool | None, native_2d_no_bias_no_overrides: bool | None
) -> dict[str, Any]:
    if dtype not in {None, "BF16"}:
        raise ValueError("Only BF16 storage reviewed")
    for value in (matching_weight, native_2d_no_bias_no_overrides):
        if value is not None and type(value) is not bool:
            raise ValueError("Boolean or unknown premise required")
    proven = matching_weight is True and native_2d_no_bias_no_overrides is True
    return {
        "input_dtype": dtype,
        "matching_weight": matching_weight,
        "native_path_premise": native_2d_no_bias_no_overrides,
        "output_storage_dtype": dtype if proven else None,
        "accumulation_dtype": None,
        "selected": False,
        "scope": "PyTorch 2.14.0 native dense 2D no-bias successful CUDA call; "
        "no autocast, tensor subclass, custom dispatch or compiled replacement",
    }


def audit_linear_path(root: Path = Path("sources")) -> dict[str, Any]:
    prior = audit_precision_chain(root)
    receipt = linear_sources(root)
    torch = torch_sources(root)
    records = {r["path"]: r for r in receipt["files"]}
    texts = {
        name: _read_verified(
            root / "runtimes/vllm" / RUNTIME_COMMIT / name, r["sha256"], r["bytes"]
        ).decode()
        for name, r in records.items()
    }
    if "torch==2.14.0" not in texts["requirements/cuda.txt"].splitlines():
        raise ValueError("CUDA dependency changed")
    shapes = plan_shapes(texts[next(n for n in texts if n.endswith("skinny_gemm_plans.py"))])
    source = load_kimi3_sources(root)
    h, latent = (source.text_config[k] for k in ("hidden_size", "routed_expert_hidden_size"))
    projections = []
    for name, shape in (("down", (latent, h)), ("up", (h, latent))):
        projections.append(
            {
                "projection": name,
                "weight_shape": list(shape),
                "skinny_plan_present": shape in shapes,
                "ordinary_cuda_branch": "F.linear" if shape not in shapes else None,
            }
        )
    return {
        "purpose": "developer_f01_ordinary_linear_audit",
        "report_version": "m2-f01-linear-1",
        "inherited_evidence": prior,
        "vllm_sources": receipt,
        "torch_sources": torch,
        "dependency": {
            "declared_torch": "2.14.0",
            "commit": COMMIT,
            "installed_environment_used": False,
        },
        "projections": projections,
        "skinny_plan_shapes": [list(s) for s in shapes],
        "evidence_lines": {
            "torch/nn/functional.py": [2382, 2384],
            "aten/src/ATen/native/Linear.cpp": [85, 140],
            "aten/src/ATen/native/LinearAlgebra.cpp": [[202, 210], [2016, 2025]],
        },
        "native_contract": native_linear_case(
            "BF16", matching_weight=True, native_2d_no_bias_no_overrides=True
        ),
        "conditional_chains": [
            chain_case(
                input_dtype="BF16",
                shared_dtype="BF16",
                linear="torch214_native_2d_bf16",
                expert=e,
                norm=n,
            )
            for e in ("MarlinExperts", "HummingIndexedExperts")
            for n in ("native", "vllm_c", "oink")
        ],
        "conditions": [
            "Ordinary CUDA auto linear, batch-invariance disabled",
            "C11 ordinary loader and no online/activation overrides",
            "Dense 2D BF16 input and matching weights, bias absent",
            "No autocast, tensor subclass, custom dispatch or compiled replacement",
            "No residual addmm shortcut; successful native operator calls",
        ],
        "remaining": [
            "Actual compilation/lowering and norm provider conditions",
            "Full expert admission and required external helpers",
            "Per-layer input premises and profile integration review",
        ],
        "default_moe_output_dtype": None,
        "f01_complete": False,
        "product_metrics_modified": False,
        "runtime_execution_verified": False,
    }
