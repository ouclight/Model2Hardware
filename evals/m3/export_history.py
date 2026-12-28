"""Export a D09 comparison from one audited v20 family. Run from the project root."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from model2hardware.cli import MAX_INPUT_BYTES, load_artifact
from model2hardware.presentation import compact_json
from model2hardware.report_bundle import _build_bundle, write_bundle

PINS = Path(__file__).resolve().parents[1] / "m2/f09n_v20_inputs.json"
SCENES = {
    "first": 0,
    "baseline": 4096,
    "s5758": 5758,
    "s5759": 5759,
    "s5760": 5760,
    "s5761": 5761,
    "history": 8192,
}
PREFIX = "kimi3.decode.baseline.decode.layer."
NODES = {"KDA": PREFIX + "001.attention", "MLA": PREFIX + "003.attention"}
STATES = {
    "conv": NODES["KDA"] + ".conv_history.storage",
    "recurrent": NODES["KDA"] + ".recurrent.storage",
    "kv": NODES["MLA"] + ".latent_kv.storage",
}
METRICS = {"flops": "FLOPs", "logical_read": "B", "logical_write": "B"}


def extract(metric, unit, expected):
    if metric["unit"] != unit or metric["status"] != expected:
        raise ValueError("unexpected unit or support state")
    field = "value" if expected == "known" else "known_subtotal"
    if type(metric[field]) is not int or metric[field] < 0:
        raise ValueError("missing or invalid amount")
    if expected == "incomplete" and (not metric["reason"] or metric["value"] is not None):
        raise ValueError("missing subtotal boundary")
    return {
        k: metric[k] for k in ("unit", "value", "known_subtotal", "status", "reason", "formula_ref")
    }


def read_point(path, expected_sha, length, mode):
    with path.open("rb") as source:
        raw = source.read(MAX_INPUT_BYTES + 1)
    if len(raw) > MAX_INPUT_BYTES or sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"unverified v20 input: {path.name}")
    artifact = json.loads(raw)
    scenario = artifact["scenario"].copy()
    if (
        scenario.pop("history_tokens") != length
        or scenario["target_tokens_per_second"] != 20
        or scenario["analysis_plan"] != f"kimi3.decode.vllm_0_34_0.latent_mla.fusion_{mode}_v20"
    ):
        raise ValueError("mismatched history or plan")
    common = (
        scenario,
        artifact["snapshot"],
        artifact["analysis"]["formula_version"],
        artifact["analysis"]["completeness"],
        artifact["semantic_coverage"],
    )
    point = {"history": length, "sha256": expected_sha}
    rows = {
        (m["node_id"], m["name"]): m["metric"]
        for m in artifact["analysis"]["metrics"]
        if m["node_id"] in NODES.values()
    }
    for name, key in NODES.items():
        point[name] = {
            k: extract(rows[key, k], unit, "known" if k == "flops" else "incomplete")
            for k, unit in METRICS.items()
        }
    stores = {s["id"]: s for s in artifact["ir"]["storages"] if s["category"] == "persistent_state"}
    point["state"] = {
        name: extract(stores[key]["capacity"], "B", "incomplete") for name, key in STATES.items()
    }
    return common, point


def collect(root, mode):
    pins = json.loads(PINS.read_bytes())
    points = []
    reference = None
    for scene, length in SCENES.items():
        common, point = read_point(
            root / mode / scene / "kimi3_decode.json", pins[f"{mode}-{scene}"], length, mode
        )
        if reference is not None and common != reference:
            raise ValueError("only history_tokens may vary")
        reference = common
        points.append(point)
    scenario, snapshot, formula, completeness, coverage = reference
    return {
        "plan": scenario["analysis_plan"],
        "model_commit": snapshot["commit"],
        "formula": formula,
        "completeness": completeness,
        "coverage": coverage,
        "target": scenario["target_tokens_per_second"],
        "nodes": NODES,
        "states": STATES,
        "baseline_sha256": pins[mode + "-baseline"],
        "points": points,
    }


def export(root, mode, out):
    comparison = collect(root, mode)
    baseline = root / mode / "baseline/kimi3_decode.json"
    files = _build_bundle(
        load_artifact(baseline), input_sha256=comparison["baseline_sha256"], comparison=comparison
    )
    write_bundle(out / mode, files)
    sidecar = out / f"history-{mode}.json"
    raw = compact_json(comparison)
    if sidecar.is_symlink() or (sidecar.exists() and sidecar.read_bytes() != raw):
        raise OSError("refusing to replace history comparison")
    if not sidecar.exists():
        with sidecar.open("xb") as stream:
            stream.write(raw)
    print(mode, sha256(files["report.html"]).hexdigest(), sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("fused", "materialized"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    export(args.root, args.mode, args.out)
