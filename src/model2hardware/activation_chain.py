"""F07-G: cross-region handoffs for the fixed, unselected single-row example."""

import hashlib
import json
from pathlib import Path

from model2hardware.activation_liveness import REFERENCES, Row, peak
from model2hardware.activation_sources import run as activation_sources
from model2hardware.kda_producer_sources import verify
from model2hardware.linear_path_sources import output_sources
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

V = 14336
PREFIX = "kimi3.decode.baseline.decode."
BASES = ("attnres/final", "moe/final", "kda/final", "mla/verified", "remaining/verified")
PINS = {
    "first": "789c2664e558b2e87df243597a12533b83d0d40aa7ab26fe9fd1a1574026f576",
    "baseline": "d2b8f1a66ba6133738848d576fefb22e5e36b04145b157ec129dca402ec913be",
    "rate": "68f55a71964f1253c60197fde270fcdf208d50472547b6f88450babb087015b3",
    "history": "f73c20fc5baf08740debecc491eac738de9242c052ced9e938d45cd34232506f",
}


def load(root: Path, scene: str) -> tuple[list[Row], list[str]]:
    key = "baseline" if scene == "repeat" else scene
    if key not in PINS:
        raise ValueError("unknown scene")
    files = [
        root / "inventory/verified" / scene / "inventory.json",
        *(root / b / (scene + ".json") for b in BASES),
    ]
    raw = [p.read_bytes() for p in files]
    hashes = [hashlib.sha256(x).digest() for x in raw]
    if hashlib.sha256(b"".join(hashes)).hexdigest() != PINS[key]:
        raise ValueError("unexpected F07-A through F report bytes")
    rows = [json.loads(x) for x in raw]
    a = rows[0]
    for label, r in zip("ABCDEF", rows, strict=True):
        if (
            r["scope"] != "F07-" + label
            or r["model_commit"] != MODEL_COMMIT
            or r["runtime_commit"] != RUNTIME_COMMIT
            or r["artifact_sha256"]
            != REFERENCES[a["history_tokens"], a["target_tokens_per_second"]]
            or r["profile_sha256"] != a["profile_sha256"]
        ):
            raise ValueError("mixed references")
    return rows, [x.hex() for x in hashes]


def evidence(root: Path) -> list[Row]:
    files = {
        r["path"]: r["sha256"]
        for loader in (activation_sources, verify, output_sources)
        for r in loader(root)["files"]
    }
    base = "vllm/model_executor/layers/"
    return [
        dict(path=base + name, sha256=files[base + name], lines=lines)
        for name, lines in (
            (
                "linear.py",
                [[248, 248], [294, 297], [439, 439], [689, 689], [745, 745], [1595, 1636]],
            ),
            ("quantization/base_config.py", [[311, 362]]),
            ("quantization/mxfp4.py", [[92, 106]]),
        )
    ]


def variants(c: Row, e: Row) -> tuple[Row, list[Row]]:
    direct = [r for r in c["cases"] if r["output_alias"] is True]
    split = [r for r in e["cases"] if r["split_gate_projection"] is True]
    if (
        len(direct) != 1
        or len(split) != 2
        or direct[0]["selected"] is not False
        or any(r["selected"] is not False or r["ordered_usage"] is not None for r in split)
        or {r["materialized_sigmoid"] for r in split} != {False, True}
    ):
        raise ValueError("expected direct MoE and both unordered split MLA cases")
    return direct[0], split


def handoffs(b: Row, c: Row, d: Row, e: Row) -> Row:
    calls = b["calls"]
    attention = {r["module"]: r for r in d["layers"] + e["layers"]}
    moe = {r["module"]: r for r in c["layers"]}
    edges = []
    # Event 0 is lookup. Odd events are AttnRes, even events are consumer modules.
    live = [("blocks", 1, 374)]
    prefix = PREFIX + "embedding.lookup"

    def link(src: str, dst: str, start: int, end: int, reads: int = 1) -> None:
        edges.append(
            dict(source=src, consumer=dst, start=start, end_exclusive=end, entry_reads=reads)
        )
        live.append((src, start, end))

    for j, call in enumerate(calls):
        t = 2 * j + 1
        layer = PREFIX + f"layer.{j // 2:03d}."
        source = call["activation_owner"]
        if j == 0:
            link(prefix, source, 0, 3)
            delta = None
        elif j % 2:
            out = layer + "attention.o_proj"
            reset = j % 24 == 1
            if reset:
                prefix = out
            delta = None if reset else out
            link(out, source, t - 1, min(t + 48, 374) if reset else t + 1)
        else:
            prev = PREFIX + f"layer.{j // 2 - 1:03d}.ffn"
            delta = prev + (".down_proj" if j == 2 else ".merge")
            if j > 2 and (
                moe[prev]["output"] != delta or moe[prev]["next_attnres"] != call["module"]
            ):
                raise ValueError("broken MoE exit")
            link(delta, source, t - 1, t + 1)
        if (
            call["step"] != j
            or call["prefix_backing"] != prefix
            or call["delta_source"] != delta
            or call["prefix_read"] != V
            or call["delta_read"] != V * int(delta is not None)
            or call["output_write"] != V
        ):
            raise ValueError("broken prefix or delta")
        if j == 186:
            link(source, "runtime.hidden_selection", t, t + 2)
        elif j % 2:
            target = layer + "ffn"
            if j > 1 and moe[target]["input"] != source:
                raise ValueError("broken MoE entry")
            link(source, target, t, t + 2, 1 if j == 1 else 3)
        else:
            target = layer + "attention"
            row = attention[target]
            sink = layer + "attention_prefix." + ("reset" if j % 24 == 0 else "add")
            if (
                row["input"] != source
                or row["output"] != target + ".o_proj"
                or row["consumer"] != sink
            ):
                raise ValueError("broken attention boundary")
            link(source, target, t, t + 2, 2 if row in e["layers"] else 1)
    if len(edges) != 374 or len({x["source"] for x in edges}) != 374:
        raise ValueError("missing or duplicate handoff")
    return dict(
        edges=edges,
        blocks=["blocks", 1, 374, 8 * V],
        boundary_peak=peak(live, {s: 8 * V if s == "blocks" else V for s, _, _ in live}),
    )


def samples(b: Row, c: Row, d: Row, e: Row, f: Row) -> list[Row]:
    """Selected interior events only. No assumptions about auxiliary completion."""
    result = []
    for group, audit in (("KDA", d), ("MLA", e), ("MoE", c)):
        for layer in audit["layers"]:
            i = int(layer["module"].split(".")[-2])
            j = 2 * i + int(group == "MoE")
            if group == "KDA":
                local = sum(
                    size for _, start, end, size in d["usage"]["intervals"] if start <= 4 < end
                )
            elif group == "MLA":
                local = sum(
                    size for _, start, end, size in e["scratch"]["buffers"] if start <= 1 < end
                )
            else:
                local = c["workspace"]["simultaneous_payload_bytes"]
            result.append(
                dict(
                    module=layer["module"],
                    group=group,
                    prefix=b["calls"][j]["prefix_backing"],
                    local_bytes=local,
                    co_live_bytes=local + 9 * V,
                )
            )
    result.append(
        dict(
            module=PREFIX + "layer.000.ffn",
            group="dense",
            prefix=b["calls"][1]["prefix_backing"],
            local_bytes=f["case"]["dense_usage"]["peak_bytes"],
            co_live_bytes=f["case"]["dense_usage"]["peak_bytes"] + 9 * V,
        )
    )
    return sorted(result, key=lambda x: x["module"])


def transfers(b: Row, moe: Row, d: Row, mla: Row, f: Row) -> Row:
    owners: dict[str, list[int]] = {}

    def add(name: str, r: int, w: int) -> None:
        if name in owners:
            raise ValueError("duplicate activation owner")
        owners[name] = [r, w]

    for call in b["calls"]:
        add(
            call["activation_owner"],
            sum(call[x + "_read"] for x in ("prefix", "delta", "block")),
            sum(call[x + "_write"] for x in ("prefix", "block", "output")),
        )
    for i in range(93):
        layer = PREFIX + f"layer.{i:03d}."
        ops = mla["operations"] if i % 4 == 3 or i == 92 else d["additional_per_layer"]
        for op in ops:
            add(layer + "attention." + op["owner"], op["read_bytes"], op["write_bytes"])
        if i:
            for op in moe["operations"]:
                add(layer + "ffn." + op["owner"], op["read_bytes"], op["write_bytes"])
    for name, pair in f["case"]["dense"].items():
        add(PREFIX + name, *pair)
    # Only the hidden row, not its indices or the token conversion.
    add(PREFIX + "embedding.lookup", 0, f["case"]["direct_embedding"]["embedding.lookup"][1])
    read, write = f["case"]["hidden_selection"]["hidden_states[logits_indices]"]
    add("runtime.hidden_selection", read - 8, write)
    return dict(
        selected=False,
        materialized_sigmoid=mla["materialized_sigmoid"],
        owners=owners,
        additional_read_bytes=sum(v[0] for v in owners.values()),
        additional_write_bytes=sum(v[1] for v in owners.values()),
    )


def audit(root: Path, scene: str, sources: Path = Path("sources")) -> Row:
    (a, b, c, d, e, f), hashes = load(root, scene)
    moe, cases = variants(c, e)
    links = handoffs(b, c, d, e)
    windows = samples(b, c, d, e, f)
    existing = {
        direction: sum(
            r[direction + "_bytes"] or r[direction + "_subtotal"] or 0 for r in a["operators"]
        )
        for direction in ("read", "write")
    }
    return dict(
        scope="F07-G",
        model_commit=MODEL_COMMIT,
        runtime_commit=RUNTIME_COMMIT,
        profile_sha256=a["profile_sha256"],
        artifact_sha256=a["artifact_sha256"],
        input_sha256=hashes,
        sources=evidence(sources),
        selected=False,
        summary=dict(
            handoffs=len(links["edges"]),
            existing_v6_subtotals=existing,
            unsupported=349,
            largest_sample_bytes=max(r["co_live_bytes"] for r in windows),
            temporary_peak_bytes=None,
            physical_traffic_bytes=None,
            complete_activation_bytes=None,
        ),
        handoffs=links,
        interior_samples=windows,
        cases=[transfers(b, moe, d, m, f) for m in cases],
        assumptions=[
            "普通单行 eager BF16、无在线覆盖、MXFP4、直接文本、无分片、有效 Decode 槽。",
            "Marlin Standard 直接归约、CUDA SiTU、vllm_c Norm、KDA 合并、MLA 分投影。",
            "两种 sigmoid 物化条件互斥。控制字段、初始化、Mid_O 访问和原计费不进入新增小计。",
            "内部事件只列块、prefix 和指定局部对象。其他引用、异步时序与真实释放未知。",
        ],
    )
