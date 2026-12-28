"""F09-B: audit active-row addresses on F09-A v8 artifacts. No product charges."""

import argparse
import hashlib
import json
from pathlib import Path

from model2hardware.addressing_coverage import field_rows, reconcile
from model2hardware.cli import MAX_INPUT_BYTES
from model2hardware.contracts import Artifact
from model2hardware.hybrid_conditions import verify_hybrid_conditions
from model2hardware.hybrid_layout import plan
from model2hardware.kimi3 import _layer_kinds
from model2hardware.linear_path_sources import addressing_sources
from model2hardware.snapshots import load_kimi3_sources
from model2hardware.source_ids import MODEL_COMMIT, RUNTIME_COMMIT

PAGE = 5760
TILE = 32
REFERENCES = {
    "327cd3aef7f8825c9e475b37017ad15270413f2a485c60dc3958674cad703a52": (
        "fused",
        "baseline",
        4096,
        20,
    ),
    "608a92e6f6eb3fd390275a71605173c15e284716a3fdc274c411f410da95a651": ("fused", "first", 0, 20),
    "8ddf492b05c4aff41bdd72d3d8b6c48f56a13ca7e743649de5a9df82af601a72": (
        "fused",
        "history",
        8192,
        20,
    ),
    "8ed6d2b99add78852a88f107be791347e6742637bc9e783f76ba9fcee98be85a": ("fused", "rate", 4096, 40),
    "a0be54556d25f64c43ac939c461d9d82303d276ba23c187e6c5537516b971f2a": (
        "fused",
        "s5758",
        5758,
        20,
    ),
    "3268a49163793049065dc5955e0c75dc9b62e8a211ecd87d73aa541418e301a5": (
        "fused",
        "s5759",
        5759,
        20,
    ),
    "3acd6f0d8fa02fd69c2e3ccbc666bfcae7ceb1e233abd4f3d68176cf00413bd4": (
        "fused",
        "s5760",
        5760,
        20,
    ),
    "6b726d2bb8877e615ff0e13e7aa5c0e77c6140b8934040e9b24eacad2fba5e5e": (
        "fused",
        "s5761",
        5761,
        20,
    ),
    "b6e4b13ca71f76d3e29f1ba1d1c22d9c7568af58027f747ff023ecf01791d9ca": (
        "materialized",
        "baseline",
        4096,
        20,
    ),
    "e766c1fc25fbc98a05e4d049fd009a444faed6e229e44e1e846c5b4025a6a4ea": (
        "materialized",
        "first",
        0,
        20,
    ),
    "259875c55e8be551fafcc164bfa442df982ac4207fd36e6c92c692783fd3e5ad": (
        "materialized",
        "history",
        8192,
        20,
    ),
    "28949203dc319b358b8cca47efb1f008a52b84e1e327663959ed85c8a6e31ce2": (
        "materialized",
        "rate",
        4096,
        40,
    ),
    "382efb49c83a0bee5b35c58f8220eee677a48bbcd49bcb61f202e7463f828c8a": (
        "materialized",
        "s5758",
        5758,
        20,
    ),
    "cd0191ae1e3a0e19662d759589644b9ed9ef62d010a4d1c327b20131d7444c8a": (
        "materialized",
        "s5759",
        5759,
        20,
    ),
    "9648f2478dcb1c66e6082e6482459cc21b2f02bce5d0d8a447ee11a2feb0725c": (
        "materialized",
        "s5760",
        5760,
        20,
    ),
    "552d78d6de26fdd67ee223459c3d1b79b8b3128729ad0943fe9d05e819adadd1": (
        "materialized",
        "s5761",
        5761,
        20,
    ),
}


def require(ok, label):
    if not ok:
        raise ValueError(f"F09-B mismatch: {label}")


def positive(x):
    return type(x) is int and x > 0


def page_id(table, col):
    require(col < len(table), "missing page")
    page = table[col]
    # Null page is outside the active, unshared case. Never index a negative slot.
    require(positive(page) and page < 2**31, "active INT32 page")
    return page


def slot(table, position, width, *, real=True, enabled=True):
    """CP=1. Disabled mapping still loads column zero for a real request."""
    require(type(position) is int and position >= 0 and positive(width), "position/width")
    if not real:
        return -1
    col, offset = divmod(position, width)
    page = page_id(table, col if enabled else 0)
    return page * width + offset if enabled else -1


def insert_location(slot_id):
    """CUDA insert guard. Negative PAD skips insertion before page decomposition."""
    require(type(slot_id) is int and -(2**63) <= slot_id < 2**63, "INT64 slot")
    return None if slot_id < 0 else divmod(slot_id, PAGE)


def read_trace(table, length, splits):
    """One logical head group. Enumerate valid lanes, never dereference masked tails."""
    require(type(length) is int and length >= 0 and positive(splits), "length/splits")
    if length == 0:  # unused row, distinct from S=0 with one visible position
        return [], 0
    width = (length + splits - 1) // splits
    trace = []
    masked = 0
    for part in range(splits):
        start = part * width
        stop = min(start + width, length)
        for tile in range(start, stop, TILE):
            for i in range(tile, tile + TILE):
                if i >= stop:
                    masked += 1
                    continue
                col, within = divmod(i, PAGE)
                trace.append((col, page_id(table, col), within))
    return trace, masked


def example(history, tables, state_width, splits):
    """Synthetic IDs only. Require one live state per KDA group and no page reuse."""
    require(
        type(history) is int and history >= 0 and positive(state_width) and state_width > history,
        "state width",
    )
    pages = history // PAGE + 1
    require(len(tables) == 4 and [len(t) for t in tables] == [1, 1, 1, pages], "active columns")
    require(len({p for t in tables for p in t}) == 3 + pages, "shared or repeated physical page")
    slots = [slot(t, history, state_width) for t in tables[:3]]
    current = slot(tables[-1], history, PAGE)
    trace, masked = read_trace(tables[-1], history + 1, splits)
    expected = [
        (col, p, j)
        for col, p in enumerate(tables[-1])
        for j in range(min(PAGE, history + 1 - col * PAGE))
    ]
    require(
        trace == expected and insert_location(current) == trace[-1][1:], "append/read disagreement"
    )
    return dict(
        kda_indices=[t[0] for t in tables[:3]],
        kda_unused_slots=slots,
        mla_slot=current,
        first=trace[0],
        last=trace[-1],
        active=len(trace),
        distinct_columns=len({r[0] for r in trace}),
        masked_lanes_per_head_group=masked,
    )


def candidates(history):
    """Named semantic events only, excluding loop control and pointer base setup."""
    require(type(history) is int and history >= 0, "history")
    n = history + 1
    return (
        dict(quotient=4, remainder=4, slot_multiply=4, slot_add=4),
        dict(
            quotient=n,
            remainder=n,
            page_i32_to_i64=n,
            page_stride_multiply=n,
            token_stride_multiply=n,
            offset_add=n,
        ),
    )


def audit(path, kinds):
    with path.open("rb") as f:
        raw = f.read(MAX_INPUT_BYTES + 1)
    digest = hashlib.sha256(raw).hexdigest()
    require(len(raw) <= MAX_INPUT_BYTES and digest in REFERENCES, "unregistered v8 input")
    mode, name, s, rate = REFERENCES[digest]
    data = Artifact.model_validate_json(raw)
    del raw
    require(
        data.snapshot
        and data.snapshot.commit == MODEL_COMMIT
        and RUNTIME_COMMIT in {c.commit for c in data.snapshot.code_sources}
        and data.analysis
        and data.analysis.formula_version == "m2-resource-20-decode-counts"
        and data.analysis.completeness == "partial"
        and data.semantic_coverage == "not_verified"
        and data.scenario.analysis_plan == f"kimi3.decode.vllm_0_34_0.latent_mla.counts_{mode}_v8"
        and (data.scenario.history_tokens, data.scenario.target_tokens_per_second) == (s, rate),
        "identity",
    )
    phase = data.scenario.id + ".decode"
    kda, mla = ([i for i, (kind, _) in enumerate(kinds) if kind == key] for key in ("KDA", "MLA"))
    fields = field_rows(phase, s, plan(s + 1, kda, mla))
    totals = reconcile(data, fields)
    producer = totals["owner"]
    roots = [f"{phase}.layer.{i:03d}.attention" for i in mla]
    ids = [producer] + [root + ".cache_read" for root in roots]
    nodes = {n.id: n for n in data.ir.nodes}
    require(
        len(ids) == 25 and {n.id for n in nodes.values() if n.support == "unsupported"} == set(ids),
        "unsupported",
    )
    tensors = {t.id: t for t in data.ir.tensors}
    metrics = {(m.node_id, m.name): m.metric for m in data.analysis.metrics}
    for root in roots:
        key = root + ".cache_read"
        before = tensors[root + ".cache_append.out"]
        after = tensors[key + ".out"]
        require(
            nodes[key].operator == "unexpanded.cache_read"
            and before.producer == root + ".cache_append"
            and key in before.consumers
            and after.producer == key
            and sorted(after.consumers) == [root + ".latent_values", root + ".qk"]
            and before.shape.value == after.shape.value == [1, s + 1, 576],
            key,
        )
    prod, read = candidates(s)
    rows = []
    for key in ids:
        require(
            all(
                metrics[key, m].status == "unknown" for m in ("macs", "flops", "special_operations")
            ),
            key,
        )
        rows.append(
            dict(
                node=key,
                proposed_events=prod if key == producer else read,
                credited_read_B=metrics[key, "logical_read"].known_subtotal,
                credited_write_B=totals["producer_write_bytes"] if key == producer else 0,
            )
        )
    tables = [[1], [2], [3], list(range(10, 10 + s // PAGE + 1))]
    return dict(
        artifact_sha256=digest,
        mode=mode,
        name=name,
        history=s,
        rate=rate,
        totals=totals,
        fields=fields,
        nodes=rows,
        synthetic_state_width=16384,
        examples={str(k): example(s, tables, 16384, k) for k in (1, 2, 4)},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="F09-A integration directory")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    root = Path("sources")
    conditions = verify_hybrid_conditions(root)
    receipt = addressing_sources(root)
    kinds = _layer_kinds(load_kimi3_sources(root).text_config)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    common = {}
    hashes = {}
    for digest, (mode, name, s, _) in REFERENCES.items():
        record = audit(args.directory / mode / name / "kimi3_decode.json", kinds)
        require(record["artifact_sha256"] == digest, "scene mismatch")
        facts = {
            k: v for k, v in record.items() if k not in ("artifact_sha256", "mode", "name", "rate")
        }
        require(common.setdefault(s, facts) == facts, "mode/rate invariance")
        dest = out / f"{mode}-{name}.json"
        dest.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
        hashes[dest.name] = hashlib.sha256(dest.read_bytes()).hexdigest()
        print(dest, flush=True)
    result = dict(
        scope="F09-B",
        model=MODEL_COMMIT,
        runtime=RUNTIME_COMMIT,
        conditions=conditions,
        receipt=receipt,
        product_updated=False,
        files=hashes,
    )
    (out / "summary.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
