"""Compare all D06 anchors in a trusted v20 baseline report with its original graph."""

import base64
import gzip
import io
import json
import sys
from collections import Counter
from pathlib import Path

from audit_delivery import MAX_BLOCK_BYTES, DataParser, digest


def read_learning(folder: Path) -> tuple[str, dict, dict]:
    parser = DataParser()
    html = (folder / "report.html").read_bytes()
    parser.feed(html.decode("utf-8"))
    bootstrap = json.loads(base64.b64decode(parser.blocks["bootstrap"], validate=True))
    key = bootstrap["learning_block"]
    packed = base64.b64decode(parser.blocks[key], validate=True)
    with gzip.GzipFile(fileobj=io.BytesIO(packed)) as stream:
        raw = stream.read(MAX_BLOCK_BYTES + 1)
    assert len(raw) <= MAX_BLOCK_BYTES and digest(raw) == bootstrap["blocks"][key]["sha256"]
    data = (folder / "analysis.json").read_bytes()
    assert digest(data) == bootstrap["input_sha256"]
    return digest(html), json.loads(raw), json.loads(data)["ir"]


def audit(folder: Path) -> dict:
    sha, home, ir = read_learning(folder)
    lessons = home["modules"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    layers = {k: n["layer_indices"][0] for k, n in nodes.items() if n["kind"] == "layer_group"}
    assert set(layers) == set(lessons) and set(layers.values()) == set(range(93))
    totals = Counter()
    links = 0
    steps = 0
    for layer, i in layers.items():
        paths = lessons[layer]
        attention = "MLA" if i % 4 == 3 or i == 92 else "KDA"
        assert set(paths) == {"AttnRes", attention} | ({"MoE"} if i else set())
        totals.update(paths.keys())
        for name, rows in paths.items():
            assert len(rows) == (5 if name == "KDA" else 4)
            for row in rows:
                steps += 1
                assert row["text"] and row["title"] and row["node_ids"]
                for anchor in row["node_ids"]:
                    assert (
                        anchor.startswith(layer + ".") and nodes[anchor]["support"] == "represented"
                    )
                    links += 1
        residual = paths["AttnRes"]
        first = ".pre_attention.sources" if i else ".pre_attention.prefix_only"
        assert layer + first in residual[0]["node_ids"]
        update = "add" if i % 12 else "reset"
        assert layer + ".attention_prefix." + update in residual[1]["node_ids"]
        assert (layer + ".block_write.copy" in residual[1]["node_ids"]) == (i % 12 == 0)
        if attention == "KDA":
            assert layer + ".attention.recurrence.update" in paths["KDA"][3]["node_ids"]
            assert layer + ".attention.recurrence.readout" in paths["KDA"][4]["node_ids"]
        else:
            assert layer + ".attention.cache_read" in paths["MLA"][2]["node_ids"]
        if i:
            assert layer + ".ffn.router.topk" in paths["MoE"][0]["node_ids"]
            assert layer + ".ffn.merge" in paths["MoE"][3]["node_ids"]
    return {"html_sha256": sha, "topics": totals, "steps": steps, "links": links}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
