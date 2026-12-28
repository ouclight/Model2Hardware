"""Check D07 labels in a trusted v20 baseline HTML against the embedded graph's source."""

import json
import sys
from collections import Counter
from pathlib import Path

from audit_modules import read_learning


def audit(folder: Path) -> dict:
    sha, home, ir = read_learning(folder)
    guide = home["data"]
    tags = guide["tags"]
    tensors = {t["id"]: t for t in ir["tensors"]}
    storage = {s["id"]: s["category"] for s in ir["storages"]}
    ops = {n["id"]: n["operator"] for n in ir["nodes"]}
    assert tags.keys() == tensors.keys() and len(tags) == 18954
    assert set(tags.values()) == set(guide["legend"])
    counts = Counter(tags.values())
    assert counts == dict(
        input=1,
        feature=561,
        weight=2596,
        view=48,
        block=8,
        conv=138,
        recurrent=138,
        kv=48,
        index=120,
        work=15293,
        scores=2,
        output=1,
    )
    states = {}
    for key, tag in tags.items():
        t = tensors[key]
        category = storage[t["storage_id"]]
        if tag in ("weight", "view"):
            assert category == "weight"
            if tag == "view":
                assert ops[t["producer"]] == "weight_view"
            else:
                assert t["role"] == "weight"
        elif tag in ("conv", "recurrent", "kv"):
            assert category == "persistent_state"
            group = states.setdefault(t["storage_id"], [])
            group.append((tag, t["role"]))
        elif tag == "input":
            assert category == "input_output" and t["role"] == "input"
        else:
            assert category == "activation"
            if tag == "block":
                assert ops[t["producer"]] == "block_write"
            if tag == "output":
                assert ops[t["producer"]] == "argmax" and not t["consumers"]
    assert len(states) == 162
    for versions in states.values():
        tag = versions[0][0]
        assert sorted(versions) == [(tag, "state_input"), (tag, "state_output")]
    assert [tags[k] for _, k in guide["overview"]] == [
        "input",
        "weight",
        "feature",
        "index",
        "scores",
        "output",
    ]
    layers = guide["layers"]
    assert len(layers) == 93
    for layer, examples in layers.items():
        i = int(layer.split(".")[-1])
        keys = [k for _, k in examples]
        expected = {"weight", "work", "feature", "index", "block"}
        expected.update({"kv", "view"} if i % 4 == 3 or i == 92 else {"conv", "recurrent"})
        assert {tags[k] for k in keys} == expected
        for k in keys:
            t = tensors[k]
            if tags[k] == "block":
                assert k.endswith(f".layer.{i - i % 12:03}.block_write.copy.out")
            if not k.startswith(layer + "."):
                assert any(c.startswith(layer + ".") for c in t["consumers"])
        assert any(k.endswith(".router.topk.out") for k in keys) == (i != 0)
    return {"html_sha256": sha, "counts": counts, "layers": len(layers), "state_pairs": len(states)}


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
