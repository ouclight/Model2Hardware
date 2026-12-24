import pytest

from model2hardware.activation_chain import BASES, load, variants


def examples():
    return (
        {"cases": [{"output_alias": x, "selected": False} for x in (False, True)]},
        {
            "cases": [
                dict(
                    split_gate_projection=s,
                    materialized_sigmoid=m,
                    selected=False,
                    ordered_usage=None if s else {},
                )
                for s in (False, True)
                for m in (False, True)
            ]
        },
    )


def test_compatible_only():
    c, e = examples()
    direct, split = variants(c, e)
    assert direct == c["cases"][1]
    assert split == e["cases"][2:]


@pytest.mark.parametrize(
    "key,value",
    [
        ("selected", True),
        ("ordered_usage", {}),
        ("split_gate_projection", False),
        ("materialized_sigmoid", True),
    ],
)
def test_bad_split(key, value):
    c, e = examples()
    e["cases"][2][key] = value
    with pytest.raises(ValueError):
        variants(c, e)


def test_no_direct():
    c, e = examples()
    c["cases"].pop()
    with pytest.raises(ValueError):
        variants(c, e)


def test_refuse_modified_bundle(tmp_path):
    for path in ["inventory/verified/first/inventory.json", *(b + "/first.json" for b in BASES)]:
        target = tmp_path / path
        target.parent.mkdir(parents=True)
        target.write_bytes(b"{}")
    with pytest.raises(ValueError, match="report bytes"):
        load(tmp_path, "first")
    with pytest.raises(ValueError, match="scene"):
        load(tmp_path, "../first")
