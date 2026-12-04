"""Create a reproducible, isolated M3 B UI stress bundle, never model evidence."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from model2hardware.cli import json_text
from model2hardware.contracts import Artifact
from model2hardware.report_bundle import build_bundle, sha256, write_bundle


def fixture():
    root = Path(__file__).resolve().parents[2]
    payload = json.loads((root / "tests/fixtures/synthetic_decode.json").read_text())
    payload["scenario"]["target_tokens_per_second"] = 10.125
    ir = payload["ir"]
    template = ir["nodes"][-1]
    for index in range(225):
        ir["nodes"].append(
            {**deepcopy(template), "id": f"op-{index:03}", "label": f"合成算子 {index}"}
        )
    ir["nodes"][5].update(
        support="unsupported",
        unsupported_reason="合成未支持算子",
        label='不支持 <script>alert("x")</script> 算子 <img src="https://example.invalid/image">',
    )
    for reference in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "file:///synthetic-only/not-a-real-file",
        "https://synthetic:example@example.invalid/",
        "//example.invalid/protocol-relative",
        "https://example.invalid/reference",
    ):
        ir["nodes"][5]["evidence"].append(
            {
                "status": "conditional",
                "reference": reference,
                "explanation": "合成链接安全用例",
                "assumptions": [],
            }
        )
    ir["dependencies"] = [{"before": "op-000", "after": "op-224", "reason": "合成跨页控制"}]
    ir["tensors"][0].update(role="state_input")
    ir["tensors"][0]["shape"] = {"value": [1, 2**53 + 1], "reason": None}
    ir["tensors"][1]["shape"] = {"value": None, "reason": "合成未知逻辑形状"}
    ir["tensors"][-1].update(role="state_output", storage_id="sx")
    inner = deepcopy(ir["tensors"][-1])
    inner.update(
        id="scalar-inner", role="intermediate", consumers=["op-000", "op-001"], storage_id="sy"
    )
    inner["shape"] = {"value": [], "reason": None}
    ir["tensors"].append(inner)
    orphan = deepcopy(ir["storages"][0])
    orphan["id"] = "orphan"
    ir["storages"].append(orphan)
    base = deepcopy(ir["storages"][0]["capacity"])

    def metric(node_id, name, unit, status, value=None, subtotal=None, precision="BF16"):
        return {
            "node_id": node_id,
            "name": name,
            "precision": {"value": precision, "reason": None},
            "metric": {
                **deepcopy(base),
                "status": status,
                "value": value,
                "unit": unit,
                "known_subtotal": subtotal,
                "reason": None if status == "known" else "合成缺口",
            },
        }

    payload["analysis"] = {
        "formula_version": "synthetic-ui-test",
        "completeness": "partial",
        "metrics": [
            metric("synthetic", "resident_capacity", "B", "incomplete", subtotal=0),
            metric("matmul", "flops", "FLOPs", "known", value=2**53 + 1),
            metric("matmul", "flops", "FLOPs", "known", value=0, precision="FP32"),
            metric("matmul", "macs", "MAC", "known", value=0),
            metric("matmul", "logical_read", "B", "unknown"),
            metric("matmul", "logical_write", "B", "incomplete", subtotal=0),
            metric("matmul", "resident_capacity", "B", "unsupported"),
            metric("matmul", "allocated_budget", "s", "known", value=0.000125),
        ],
    }
    payload["runtime_bindings"] = [
        {
            "node_ids": ["matmul", "op-000"],
            "framework": "vllm",
            "version": "0.34.0",
            "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
            "status": "unresolved",
            "symbols": ["synthetic_symbol"],
            "primitives": ["synthetic_collective"],
            "conditions": {"backend": {"value": None, "reason": "合成未知条件"}},
            "reason": "隔离 UI 夹具，不是实际 kernel 映射",
            "evidence": deepcopy(template["evidence"]),
        }
    ]
    return Artifact.model_validate(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    artifact = fixture()
    raw = json_text(artifact.model_dump(mode="json")).encode()
    write_bundle(args.output_dir, build_bundle(artifact, input_sha256=sha256(raw)))
    print("exported synthetic UI stress fixture; not model analysis")


if __name__ == "__main__":
    main()
