"""Independently check I02 storage, stage ownership and I01 JSON/CSV differences."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

OLD = "MLA 仅计更新后有效 KV 一份，完整池、保留页、尾部空位及分配开销未知。"
NEW = "MLA 层仅计更新后有效 KV 一份，尾页余量归 Decode 阶段，完整池和分配开销未知。"
BEFORE = "F06-I01 仅选择混合缓存和寻址条件，沿用 v5 公式，尚未计入请求块余量和新增寻址读写。"
AFTER = "F06-I02 已计请求块内三项余量。池级保留块不摊入请求，整池容量未知，尚未计入新增寻址读写。"
FORMULA = "docs/M2_F06_INTEGRATION_SPEC.md#3-请求容量和池级说明"
VERSION = "m2-resource-12-hybrid-capacity"


def require(ok, label):
    if not ok:
        raise ValueError(f"F06-I02 mismatch: {label}")


def normalize(obj):
    for key in ("reason", "explanation"):
        if obj.get(key):
            obj[key] = obj[key].replace(OLD, NEW).replace(BEFORE, AFTER)
    return obj


def verify(current, history, speed, previous=None, *, from_v5=False):
    with (current / "kimi3_decode.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    summary = check_capacity(data, current, history, speed, VERSION)
    if previous:
        before = expected_capacity(previous, data, summary["extra"], from_v5)
        for key in before:
            require(before[key] == data[key], key)
        require(before.keys() == data.keys(), "fields")
        with (
            (previous / "kimi3_decode.nodes.csv").open(newline="", encoding="utf-8") as f,
            (current / "kimi3_decode.nodes.csv").open(newline="", encoding="utf-8") as g,
        ):
            left, right = csv.DictReader(f), csv.DictReader(g)
            require(left.fieldnames == right.fieldnames, "header")
            count = 0
            for row, actual in zip(left, right, strict=True):
                adjust_capacity_row(row, before, summary["extra"], from_v5)
                require(row == actual, (row["node_id"], row["metric"]))
                count += 1
            require(count == len(data["analysis"]["metrics"]), "rows")
    return summary


def check_capacity(data, current, history, speed, version):
    scenario, ir = data["scenario"], data["ir"]
    root = scenario["id"]
    phase = root + ".decode"
    owners = {phase, root}
    standalone = current.parent / f"scenario-{current.name}.json"
    require(json.loads(standalone.read_bytes()) == scenario, "standalone scenario")
    require(
        scenario["history_tokens"] == history and scenario["target_tokens_per_second"] == speed,
        "inputs",
    )
    require(scenario["analysis_plan"].endswith("_hybrid_v6"), "plan")
    require(data["analysis"]["formula_version"] == version, "version")
    require(data["analysis"]["completeness"] == "partial" and not data["runtime_bindings"], "scope")
    require(data["semantic_coverage"] == "not_verified", "coverage")
    require(len(ir["nodes"]) == 18392 and len(ir["tensors"]) == 18954, "graph")
    require(sum(n["support"] == "unsupported" for n in ir["nodes"]) == 349, "unsupported")
    stores = {s["id"]: s for s in ir["storages"]}
    require(len(stores) == len(ir["storages"]) == 17683, "storage count")
    refs = Counter(t["storage_id"] for t in ir["tensors"])
    active = {}
    tokens = history + 1
    for i in range(93):
        prefix = f"{phase}.layer.{i:03d}.attention."
        if i % 4 == 3 or i == 92:
            active[prefix + "latent_kv.storage"] = tokens * 576 * 2
        else:
            active[prefix + "conv_history.storage"] = 3 * 36864 * 2
            active[prefix + "recurrent.storage"] = 96 * 128 * 128 * 4
    for sid, size in active.items():
        metric = stores[sid]["capacity"]
        require(
            refs[sid] == 2
            and metric["status"] == "incomplete"
            and metric["known_subtotal"] == size,
            sid,
        )
    page = 5760 * 1152
    blocks = 4 + history // 5760
    request = blocks * 24 * page
    expected = {
        phase + ".hybrid.kda_padding": 69 * (page - 221184 - 6291456),
        phase + ".hybrid.unused_layers": (3 * 24 - 69) * page,
        phase + ".hybrid.mla_tail": (-tokens) % 5760 * 24 * 1152,
    }
    extra = sum(expected.values())
    require(sum(active.values()) + extra == request, "request bytes")
    require(
        {s for s in stores if stores[s]["category"] == "persistent_state"}
        == active.keys() | expected.keys(),
        "state coverage",
    )
    for sid, size in expected.items():
        m = stores[sid]["capacity"]
        require(
            not refs[sid] and m["status"] == "known" and m["value"] == size and m["unit"] == "B",
            sid,
        )
        require(
            m["formula_ref"] == FORMULA and m["evidence"]["status"] == "conditional", "evidence"
        )
    capacities = {
        r["node_id"]: r["metric"]
        for r in data["analysis"]["metrics"]
        if r["name"] == "resident_capacity"
    }
    subtotal = 1559965580416 + request
    for key, metric in capacities.items():
        text = metric["reason"] or ""
        require(("null 块" in text) == (key == phase), "pool ownership")
        if key == phase:
            require(str(request + 24 * page) in text, "shared reserve")
        if key in owners:
            require(
                metric["status"] == "incomplete"
                and metric["value"] is None
                and metric["known_subtotal"] == subtotal,
                key,
            )
            require(metric["evidence"]["explanation"] == text and str(request) in text, "scope")
            require(
                all(stores[s]["capacity"]["evidence"]["explanation"] in text for s in expected),
                "breakdown",
            )
    require(owners <= capacities.keys(), "missing owner")
    return dict(history=history, rate=speed, extra=extra, request=request, subtotal=subtotal)


def expected_capacity(previous, data, extra, from_v5):
    root = data["scenario"]["id"]
    owners = {root, root + ".decode"}
    capacities = {
        r["node_id"]: r["metric"]
        for r in data["analysis"]["metrics"]
        if r["name"] == "resident_capacity"
    }
    if from_v5:
        from audit_f06_configuration import expected_configuration

        before = expected_configuration(previous, scope=AFTER, normalize=normalize)
    else:
        with (previous / "kimi3_decode.json").open(encoding="utf-8") as stream:
            before = json.load(stream, object_hook=normalize)
    require(before["analysis"]["formula_version"] == "m2-resource-11-weight-reads", "I01")
    before["analysis"]["formula_version"] = VERSION
    for r in before["analysis"]["metrics"]:
        key = r["node_id"]
        if key in owners and r["name"] == "resident_capacity":
            m = r["metric"]
            m["known_subtotal"] += extra
            m["reason"] = m["evidence"]["explanation"] = capacities[key]["reason"]
    additions = data["ir"]["storages"][-3:]
    require(
        [s["id"] for s in additions]
        == [root + ".decode.hybrid." + k for k in ("kda_padding", "unused_layers", "mla_tail")],
        "addition order",
    )
    before["ir"]["storages"].extend(additions)
    return before


def adjust_capacity_row(row, before, extra, from_v5):
    scenario = before["scenario"]
    root = scenario["id"]
    owners = {root, root + ".decode"}
    key = row["node_id"]
    if from_v5:
        require(row["analysis_plan"].endswith("_weights_v5"), "CSV v5")
        row["analysis_plan"] = scenario["analysis_plan"]
        if key == root:
            row["node_source"] += ";" + FORMULA.split("#")[0]
    if row["metric"] == "resident_capacity":
        row["reason"] = row["reason"].replace(OLD, NEW)
        if key in owners:
            row["known_subtotal"] = str(int(row["known_subtotal"]) + extra)
            row["reason"] = next(
                r["metric"]["reason"]
                for r in before["analysis"]["metrics"]
                if r["node_id"] == key and r["name"] == "resident_capacity"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument(
        "--from-v5", action="store_true", help="derive I01 from v5 on a clean checkout"
    )
    parser.add_argument("i02", type=Path)
    args = parser.parse_args()
    cases = {"first": (0, 20), "baseline": (4096, 20), "rate": (4096, 40), "history": (8192, 20)}
    for name, (history, speed) in cases.items():
        print(
            json.dumps(
                verify(args.i02 / name, history, speed, args.previous / name, from_v5=args.from_v5)
            )
        )
    for history in range(5758, 5762):
        print(json.dumps(verify(args.i02 / f"s{history}", history, 20)))
