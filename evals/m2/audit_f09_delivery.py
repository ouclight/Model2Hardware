"""Verify v9 through v20 product, legacy, export and offline browser receipts together."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from audit_f03_delivery import CASES, FILES, browser_checks, digest, read
from audit_f09_product import require

MODES = ("fused", "materialized")
JSON = "kimi3_decode.json"
CSV = "kimi3_decode.nodes.csv"


def legacy_digest(path):
    """Hash uncompressed contents when the fresh compatibility copy was gzipped."""
    if path.exists():
        return digest(path)
    with gzip.open(str(path) + ".gz", "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def legacy(root, version="v9"):
    old = root / "integration"
    new = root / version / "compatibility"
    names = ["default", "c5", "v2", "v3", "v4", "v5", "v6", *MODES, "v8_fused", "v8_materialized"]
    for number in range(9, int(version[1:])):
        names.extend(f"v{number}_{mode}" for mode in MODES)
    for name in names:
        prior = old / "compatibility"
        case = name
        tag, sep, mode = name.partition("_")
        if sep:
            prior = (old if tag == "v8" else root / tag) / mode
            case = "baseline"
        for a, b in [
            (f"scenario-{name}.json", f"scenario-{case}.json"),
            (f"{name}/{JSON}", f"{case}/{JSON}"),
            (f"{name}/{CSV}", f"{case}/{CSV}"),
        ]:
            require(legacy_digest(new / a) == digest(prior / b), a)
    return names


def details(path, version="v9"):
    ui = read(path)
    n = sum(len(value) for key, value in ui.items() if key.endswith("_boundary_checks"))
    if int(version[1:]) >= 10:
        expected = []
        for i in ("001", "011", "092"):
            key = f"kimi3.decode.baseline.decode.layer.{i}.ffn.merge.out"
            expected.extend(
                [
                    ("tensor", key, ["BF16", "单份有效载荷", "view"]),
                    ("storage", key + ".storage", ["14336 B", "F-C-MERGE-1"]),
                ]
            )
        if int(version[1:]) >= 11:
            for i in ("001", "011", "092"):
                for branch in ("shared.down_proj", "routed_up_proj"):
                    key = f"kimi3.decode.baseline.decode.layer.{i}.ffn.{branch}.out"
                    expected.extend(
                        [
                            ("tensor", key, ["BF16 操作数", "库请求 FP32", "内部归约精度未知"]),
                            ("storage", key + ".storage", ["14336 B", "F-C-MOE-PROJ-1"]),
                        ]
                    )
        if int(version[1:]) >= 12:
            aliases = []
            for i in ("000", "001", "092"):
                prefix = f"kimi3.decode.baseline.decode.layer.{i}.ffn."
                dense = i == "000"
                pair = prefix if dense else prefix + "shared."
                half = 67584 if dense else 12288
                sid = pair + "gate_up_proj.out.storage"
                aliases.append(sid)
                down = prefix + ("down_proj.out" if dense else "routed_down_proj.out")
                expected.extend(
                    [
                        ("tensor", pair + "gate_proj.out", ["Gate 前半区", f"[0, {half}) B"]),
                        ("tensor", pair + "up_proj.out", ["Up 后半区", f"[{half}, {2 * half}) B"]),
                        ("storage", sid, [f"{2 * half} B", "F-C-FFN-1", "Gate/Up 共享"]),
                        ("tensor", down, ["独立下投影", "BF16"]),
                        (
                            "storage",
                            down + ".storage",
                            ["14336 B" if dense else "7168 B", "F-C-FFN-1"],
                        ),
                    ]
                )
            require(ui["ffn_alias_navigation"] == aliases, "FFN navigation")
        if int(version[1:]) >= 13:
            navigation = []
            for i in ("000", "046", "090"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.attention."
                shared = base + "in_proj_qkvgfab.out.storage"
                for role, start, width in [
                    ("q", 0, 24576),
                    ("k", 24576, 24576),
                    ("v", 49152, 24576),
                    ("g", 73728, 24576),
                    ("f_a", 98304, 256),
                    ("b", 98560, 192),
                    ("f_b", 0, 24576),
                    ("o", 0, 14336),
                ]:
                    expected.append(
                        (
                            "tensor",
                            base + role + "_proj.out",
                            [f"[{start}, {start + width}) B", "BF16"],
                        )
                    )
                fb = base + "f_b_proj.out.storage"
                for sid, size in (
                    (shared, 98752),
                    (fb, 24576),
                    (base + "o_proj.out.storage", 14336),
                ):
                    expected.append(("storage", sid, [f"{size} B", "F-C-KDA-PROJ-1"]))
                navigation.extend(
                    [
                        [base + "f_a_proj.out", shared, base + "b_proj.out"],
                        [base + "g_proj.out", shared, base + "output_gate_heads.out"],
                        [base + "f_b_proj.out", fb, base + "gate_heads.out"],
                    ]
                )
            require(ui["kda_projection_navigation"] == navigation, "KDA projection navigation")
        if int(version[1:]) >= 14:
            paths = []
            for i in ("001", "011", "092"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.ffn.selected_experts."
                sid = base + "gate_up_proj.out.storage"
                paths.append([base + "gate_proj.out", sid, base + "up_proj.out"])
                for role, first, last in [
                    ("gate", "[0, 6144) B", "[184320, 190464) B"),
                    ("up", "[6144, 12288) B", "[190464, 196608) B"),
                ]:
                    expected.append(
                        (
                            "tensor",
                            base + role + "_proj.out",
                            ["非连续视图", "行跨度 12288 B", first, last, "复用前 114688 B"],
                        )
                    )
                expected.append(("storage", sid, ["196608 B", "F-C-EXPERT-PROJ-1", "总峰值未知"]))
            require(ui["expert_workspace_navigation"] == paths, "expert navigation")
        if int(version[1:]) >= 15:
            paths = []
            for i in ("003", "091", "092"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.attention."
                qkv = base + "fused_qkv_a_proj.out.storage"
                q = base + "q_b_proj.out.storage"
                paths.extend(
                    [
                        [base + "q_a_proj.out", qkv, base + "kv_shared.out"],
                        [base + "q_nope.out", q, base + "q_shared.out"],
                    ]
                )
                for role, lo, hi in [
                    ("q_a_proj", 0, 3072),
                    ("kv_a_proj", 3072, 4224),
                    ("kv_latent", 3072, 4096),
                    ("kv_shared", 4096, 4224),
                    ("q_heads", 0, 384),
                    ("q_nope", 0, 256),
                    ("q_shared", 256, 384),
                ]:
                    delta = 36480 if hi <= 384 else 0
                    expected.append(
                        (
                            "tensor",
                            base + role + ".out",
                            [
                                f"行跨度 {384 if delta else 4224} B",
                                f"首行 [{lo}, {hi}) B",
                                f"末行 [{lo + delta}, {hi + delta}) B",
                            ],
                        )
                    )
                for sid, size in [
                    (qkv, 4224),
                    (q, 36864),
                    (base + "g_proj.out.storage", 24576),
                    (base + "o_proj.out.storage", 14336),
                ]:
                    expected.append(("storage", sid, [f"{size} B", "F-C-MLA-LINEAR-1"]))
            require(ui["mla_linear_navigation"] == paths, "MLA linear navigation")
        if int(version[1:]) >= 16:
            paths = []
            for i in ("003", "091", "092"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.attention."
                qid = base + "q_absorb.out"
                vid = base + "v_expand.out"
                flat = base + "flatten.out"
                sid = vid + ".storage"
                expected.extend(
                    [
                        (
                            "tensor",
                            qid,
                            ["调用 [96,1,512]", "输入头跨度 384 B", "输出头跨度 1024 B"],
                        ),
                        ("tensor", vid, ["调用 [96,1,128]", "不读 LSE", "预分配 attn_out"]),
                        ("tensor", flat, ["共享", "24576 B"]),
                        ("storage", qid + ".storage", ["98304 B", "F-C-MLA-BMM-1"]),
                        ("storage", sid, ["24576 B", "F-C-MLA-BMM-1"]),
                    ]
                )
                paths.append([vid, sid, flat])
            require(ui["mla_bmm_navigation"] == paths, "MLA BMM navigation")
        if int(version[1:]) >= 17:
            for i in ("003", "091", "092"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.attention."
                qk = base + "qk.out"
                pv = base + "pv.out"
                expected.extend(
                    [
                        ("tensor", qk, ["完整分数矩阵未独立写出", "片上用量与溢出未知"]),
                        ("storage", qk + ".storage", ["未知", "完整分数矩阵未独立写出"]),
                        (
                            "tensor",
                            pv,
                            ["BF16 latent O 98304 B", "独立 LSE 192 B", "V 扩展只读 O 和权重"],
                        ),
                        ("storage", pv + ".storage", ["98304 B", "F-C-MLA-ATTENTION-1"]),
                    ]
                )

        if int(version[1:]) >= 18:
            for i in ("000", "045", "090"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.attention."
                r = base + "recurrence."
                for role, label in (("prediction", "更新前预测"), ("readout", "更新后读出")):
                    tid = r + role + ".out"
                    expected.append(("tensor", tid, [label, "未独立写出", "tl.sum"]))
                    expected.append(("storage", tid + ".storage", [label, "未知", "溢出未知"]))
                expected.extend(
                    [
                        ("node", base + "recurrent_write", ["region=", "6291456 B"]),
                        ("node", r + "cast_back", ["runtime.copy_to_core", "49152 B"]),
                    ]
                )
        if int(version[1:]) >= 19:
            for i in ("001", "046", "092"):
                base = f"kimi3.decode.baseline.decode.layer.{i}.ffn.selected_experts."
                expected.extend(
                    [
                        ("tensor", base + "down_proj.out", ["加权前投影", "未独立写出"]),
                        ("storage", base + "down_proj.out.storage", ["未知", "写小计 114688 B"]),
                        ("tensor", base + "weight_view.out", ["FP32"]),
                        (
                            "tensor",
                            base + "weighted.out",
                            ["复用 workspace2", "写入已归 down_proj"],
                        ),
                        (
                            "storage",
                            base + "weighted.out.storage",
                            ["114688 B", "F-C-EXPERT-WEIGHTED-1"],
                        ),
                        ("tensor", base + "combine.out", ["FP32 累加", "控制依赖"]),
                        (
                            "storage",
                            base + "combine.out.storage",
                            ["7168 B", "F-C-EXPERT-COMBINE-1"],
                        ),
                        ("node", base + "down_proj", ["98304 B", "114688 B"]),
                        ("node", base + "weighted", ["未知"]),
                        ("node", base + "combine", ["114688 B", "7168 B", "无 finalize 复制"]),
                    ]
                )
        if version == "v20":
            phase = "kimi3.decode.baseline.decode"
            for suffix, terms, rows, width in [
                ("layer.000.pre_attention", ["首层 native", "28672 B"], 1, 7168),
                ("layer.012.pre_attention", ["1 个历史块", "43008 B"], 1, 7168),
                ("layer.012.pre_ffn", ["前缀引用替换", "2 个历史块"], 1, 7168),
                ("final_attnres", ["8 个历史块", "143360 B"], 1, 7168),
                ("layer.000.ffn.situ", ["Gate/Up", "67584 B"], 1, 33792),
                ("layer.012.ffn.shared.situ", ["Gate/Up", "12288 B"], 1, 6144),
                ("layer.092.ffn.selected_experts.situ", ["复用 workspace13", "98304 B"], 16, 3072),
            ]:
                key = phase + "." + suffix + ".cast_back"
                tid = key + ".out"
                amount = f"{2 * rows * width} B"
                rule = "F-C-SITU-1" if suffix.endswith("situ") else "F-C-ATTNRES-1"
                expected.extend(
                    [
                        ("tensor", tid, terms),
                        ("storage", tid + ".storage", [amount, rule]),
                        ("node", key, [amount]),
                    ]
                )
            for suffix, term in [
                ("layer.000.pre_attention.prefix_only", "融合内部视图"),
                ("layer.012.pre_attention.score_product", "保留权重读取 14336 B"),
                ("layer.012.pre_attention.weights_view", "融合内部视图"),
                ("layer.012.attention_prefix.reset", "前缀引用替换"),
                ("layer.012.block_write.copy", "保存更新后的前缀"),
                ("layer.092.residual.add", "final_attnres.cast_back"),
                ("layer.000.ffn.situ.gate_mul", "融合内部计算"),
                ("layer.012.ffn.shared.situ.up_float", "融合内部计算"),
                ("layer.092.ffn.selected_experts.situ.multiply", "融合内部计算"),
            ]:
                tid = phase + "." + suffix + ".out"
                expected.append(("tensor", tid, [term, "激活读写归"]))
        require(
            [(r["kind"], r["id"], r["checked_text"]) for r in ui["f09_boundary_checks"]]
            == expected,
            "merge details",
        )
    require(
        n
        == {
            "v9": 88,
            "v10": 94,
            "v11": 106,
            "v12": 121,
            "v13": 154,
            "v14": 163,
            "v15": 196,
            "v16": 211,
            "v17": 223,
            "v18": 241,
            "v19": 271,
            "v20": 301,
        }[version]
        and ui["visual_acceptance"] == "requires_human_review",
        "interaction",
    )
    for group, suffix, terms in [
        ("f08", "metadata.addressing", {"active_slot_mapping", "16 count", "F-C-SLOT-1"}),
        ("f08", "layer.003.attention.cache_read", {"paged_kv_read", "24582 count", "F-C-PAGE-1"}),
        ("f06", "layer.092.attention.cache_read", {"incomplete", "represented"}),
    ]:
        found = [
            r
            for r in ui[group + "_boundary_checks"]
            if r["id"] == "kimi3.decode.baseline.decode." + suffix
        ]
        require(
            len(found) == 1
            and found[0]["kind"] == "node"
            and terms <= set(found[0]["checked_text"]),
            suffix,
        )
    return n


def audit(root, version="v9"):
    product = root / version
    bundle = (
        root
        / {
            "v9": "acceptance",
            "v10": "merge/acceptance",
            "v11": "contractions/acceptance",
            "v12": "ffn/acceptance",
            "v13": "remaining/acceptance",
            "v14": "expert-workspace/acceptance",
            "v15": "mla-linear/acceptance",
            "v16": "mla-bmm/acceptance",
            "v17": "mla-attention/acceptance",
            "v18": "kda-recurrence/acceptance",
            "v19": "expert-down/acceptance",
            "v20": "fusion/acceptance",
        }[version]
    )
    rows = 0
    reports = {}
    for mode in MODES:
        base = product / mode
        out = bundle / mode
        reports[mode] = {}
        for case in (*CASES, "first", "s5758", "s5759", "s5760", "s5761"):
            record = read(product / "audit" / f"{mode}-{case}.json")
            require(
                record["name"] == case
                and record["mode"] == mode
                and record["nodes"] == 18392
                and record["changed"]
                == {
                    "v9": 177,
                    "v10": 92,
                    "v11": 184,
                    "v12": 279,
                    "v13": 276,
                    "v14": 184,
                    "v15": 120,
                    "v16": 48,
                    "v17": 24,
                    "v18": 138,
                    "v19": 276,
                    "v20": 7438,
                }[version]
                and record["unsupported"] == 0
                and record["sha256"] == digest(base / case / JSON)
                and record["csv_sha256"] == digest(base / case / CSV),
                (mode, case),
            )
            rows += record["metric_rows"]
            if case not in CASES:
                continue
            receipt = read(out / f"delivery-{case}.json")
            hashes = {name: digest(out / case / name) for name in FILES}
            require(
                receipt["status"] == "delivery_data_verified"
                and receipt["visual_acceptance"] == "requires_human_review"
                and receipt["metrics"] == record["metric_rows"]
                and hashes == {k: v["sha256"] for k, v in receipt["files"].items()}
                and hashes["analysis.json"] == record["sha256"]
                and hashes["nodes.csv"] == record["csv_sha256"]
                and {"canonical_downloads", "all_original_fields", "all_presentation_records"}
                <= set(receipt["checks"]),
                case,
            )
            browsers = {}
            for browser in ("chromium", "firefox"):
                checks = {"version": browser_checks(out / "browser", case, browser, hashes)}
                if case == "baseline":
                    checks["details"] = details(
                        out / "browser" / f"interaction-baseline-{browser}.json", version
                    )
                browsers[browser] = checks
            reports[mode][case] = dict(files=hashes, browsers=browsers)
        for name in FILES:
            require(digest(out / "repeat" / name) == reports[mode]["baseline"]["files"][name], name)
        for name in (JSON, CSV):
            require(digest(base / "repeat" / name) == digest(base / "baseline" / name), name)
        require(digest(base / "roundtrip.json") == digest(base / "baseline" / JSON), "roundtrip")
    require(
        rows == 1574704
        and len({v["files"]["report.html"] for m in reports.values() for v in m.values()}) == 6,
        "matrix",
    )
    return dict(
        reports=reports,
        legacy=legacy(root, version),
        metric_rows=rows,
        visual_acceptance="requires_human_review",
        review_sha256=reports["fused"]["baseline"]["files"]["report.html"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--version",
        choices=("v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20"),
        default="v9",
    )
    args = parser.parse_args()
    print(json.dumps(audit(args.root, args.version), sort_keys=True, indent=2))
