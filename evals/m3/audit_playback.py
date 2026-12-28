"""Check D08 player references against the original v20 graph in a trusted local export."""

import json
import sys
from collections import Counter
from pathlib import Path

from audit_modules import read_learning


def audit(folder: Path) -> dict:
    sha, home, ir = read_learning(folder)
    tracks = home["playback"]
    nodes = {n["id"]: n for n in ir["nodes"]}
    tensors = home["data"]["tags"]
    outputs = {t["producer"] for t in ir["tensors"] if t["id"] in tensors}
    assert len(tracks) == 373
    assert len(tracks["decode"]) == 5 and len(tracks["layers"]) == 93
    assert tracks["decode"][1]["node_ids"] == tracks["layers"][-1]["node_ids"]
    assert [nodes[f["node_ids"][0]]["operator"] for f in tracks["decode"]] == [
        "embedding_lookup",
        "elementwise_add",
        "multiply",
        "matmul",
        "argmax",
    ]
    lengths = Counter()
    links = 0
    for name, frames in tracks.items():
        lengths[len(frames)] += 1
        for step in frames:
            assert step["title"] and step["text"] and step["node_ids"]
            for key in step["node_ids"]:
                n = nodes[key]
                assert n["support"] == "represented" and n["kind"] == "operator"
                assert key in outputs, key
                if name not in ("decode", "layers"):
                    assert key.startswith(
                        name.split(".layer.")[0] + ".layer." + name.split(".layer.")[1][:3] + "."
                    )
                links += 1
    for i, frame in enumerate(tracks["layers"]):
        layer = frame["node_ids"][0].removesuffix(".residual.add")
        assert nodes[layer]["layer_indices"] == [i]
        steps = tracks[layer]
        assert len(steps) == (7 if i % 12 == 0 else 6)
        assert steps[-1]["node_ids"] == frame["node_ids"]
        update = "add" if i % 12 else "reset"
        assert steps[-4]["node_ids"] == [layer + ".attention_prefix." + update]
        if i % 12 == 0:
            assert steps[1]["node_ids"] == [layer + ".block_write.copy"]
        branches = steps[-2]["node_ids"]
        if i:
            assert branches == [
                layer + ".ffn." + k for k in ("merge", "shared.down_proj", "routed_up_proj")
            ]
        else:
            assert branches == [layer + ".ffn.down_proj"]
        for topic, chapter in home["modules"][layer].items():
            frames = tracks[layer + "." + topic]
            for step, source in zip(frames, chapter, strict=True):
                assert step["node_ids"] == [
                    k for k in source["node_ids"] if nodes[k]["kind"] == "operator"
                ]
    return {
        "html_sha256": sha,
        "tracks": len(tracks),
        "lengths": lengths,
        "steps": sum(map(len, tracks.values())),
        "links": links,
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
