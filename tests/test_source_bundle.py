import hashlib
import importlib.util
import io
import json
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location("source_bundle", REPO / "scripts/source_bundle.py")
assert SPEC is not None and SPEC.loader is not None
BUNDLE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = BUNDLE
SPEC.loader.exec_module(BUNDLE)


@pytest.fixture
def tiny_bundle(tmp_path):
    entries = {}
    for name, data in [
        ("models/synthetic/config.json", b"{}\n"),
        ("runtimes/x/test.py", b"# data\n"),
    ]:
        path = tmp_path / "input" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        entries[name] = BUNDLE.Entry(name, len(data), hashlib.sha256(data).hexdigest(), path)
    bundle = tmp_path / "bundle"
    identity = {"receipt_sha256": "a" * 64, "licenses_sha256": "b" * 64}
    BUNDLE.pack(entries, bundle, identity)
    return entries, bundle, identity


def test_roundtrip_deterministic_and_preserves_unrelated_files(tiny_bundle, tmp_path):
    entries, bundle, identity = tiny_bundle
    before = {p.name: p.read_bytes() for p in bundle.iterdir()}
    BUNDLE.pack(entries, bundle, identity)
    assert before == {p.name: p.read_bytes() for p in bundle.iterdir()}
    restored = tmp_path / "restored"
    restored.mkdir()
    (restored / "README.md").write_text("keep")
    for _ in range(2):
        BUNDLE.restore(entries, bundle, identity, restored)
    for name, entry in entries.items():
        assert (restored / name).read_bytes() == entry.source.read_bytes()
    assert (restored / "README.md").read_text() == "keep"


def test_conflict_preflight_writes_nothing(tiny_bundle, tmp_path):
    entries, bundle, identity = tiny_bundle
    target = tmp_path / "restored"
    last_name = list(entries)[-1]
    path = target / last_name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"user data")
    with pytest.raises(ValueError, match="mismatch"):
        BUNDLE.restore(entries, bundle, identity, target)
    assert path.read_bytes() == b"user data"
    assert not (target / list(entries)[0]).exists()


@pytest.mark.parametrize("name", ["../escape", "/absolute", "a/../x", "a//x", "a\\x", "C:/x", "."])
def test_rejects_unsafe_paths(tmp_path, name):
    with pytest.raises(ValueError):
        BUNDLE.safe_path(tmp_path, name)


def test_rejects_symlinked_parent(tiny_bundle, tmp_path):
    entries, bundle, identity = tiny_bundle
    target = tmp_path / "restored"
    target.mkdir()
    (target / "models").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="Symlinks"):
        BUNDLE.restore(entries, bundle, identity, target)
    assert not (target / "runtimes").exists()


def test_bad_archive_hash_writes_nothing(tiny_bundle, tmp_path):
    entries, bundle, identity = tiny_bundle
    path = bundle / "sources.zip"
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="mismatch"):
        BUNDLE.restore(entries, bundle, identity, tmp_path / "restored")
    assert not (tmp_path / "restored").exists()


def test_receipt_identity_must_match(tiny_bundle):
    entries, bundle, identity = tiny_bundle
    with pytest.raises(ValueError, match="identity"):
        BUNDLE.restore(entries, bundle, {**identity, "receipt_sha256": "c" * 64}, None)


@pytest.mark.parametrize("kind", ["extra", "missing", "duplicate", "symlink", "content", "size"])
def test_rejects_invalid_members(tiny_bundle, kind):
    entries, _, _ = tiny_bundle
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for i, (name, entry) in enumerate(entries.items()):
            if kind == "missing" and i == 0:
                continue
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            data = entry.source.read_bytes()
            if i == 0:
                if kind == "symlink":
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                if kind == "content":
                    data = b"x" * len(data)
                if kind == "size":
                    data += b"x"
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        if kind == "extra":
            archive.writestr("../escape", b"bad")
        if kind == "duplicate":
            with pytest.warns(UserWarning):
                archive.writestr(list(entries)[0], b"{}\n")
    with zipfile.ZipFile(stream) as archive, pytest.raises(ValueError):
        BUNDLE.verify_archive(archive, entries)


def test_changed_source_or_existing_bundle_cannot_be_overwritten(tiny_bundle):
    entries, bundle, identity = tiny_bundle
    first = next(iter(entries.values()))
    first.source.write_bytes(b"changed")
    before = (bundle / "sources.zip").read_bytes()
    with pytest.raises(ValueError):
        BUNDLE.pack(entries, bundle, identity)
    assert (bundle / "sources.zip").read_bytes() == before
    with pytest.raises(ValueError):
        BUNDLE.write_new(bundle / "sources.zip", b"overwrite")
    assert (bundle / "sources.zip").read_bytes() == before


def test_repository_receipt_mapping_matches_m0(tmp_path):
    spec = importlib.util.spec_from_file_location("m0_layout", REPO / "evals/m0/evidence_layout.py")
    assert spec is not None and spec.loader is not None
    layout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layout)
    manifest = json.loads((REPO / BUNDLE.RECEIPT).read_bytes())
    entries, _ = BUNDLE.load_entries(REPO, tmp_path)
    assert len(entries) == 313  # 311 original files + 2 separately recorded licenses.
    for row in manifest["files"]:
        expected = layout.source_path(tmp_path, manifest, row["path"])
        assert expected == tmp_path / BUNDLE.source_relative(manifest, row["path"])
    for entry in entries.values():
        assert entry.path.startswith(("models/moonshotai/Kimi-K3/", "runtimes/vllm/"))
        assert not entry.path.endswith(".safetensors")


def test_pins_cover_direct_and_build_dependencies():
    import tomllib

    config = tomllib.loads((REPO / "pyproject.toml").read_text())
    pins = set((REPO / "repro/requirements-dev-py312.txt").read_text().splitlines())
    expected = (
        config["project"]["dependencies"]
        + config["project"]["optional-dependencies"]["dev"]
        + config["build-system"]["requires"]
    )
    assert set(expected) <= pins
    for line in pins:
        if line and not line.startswith("#"):
            assert "==" in line and "@" not in line and "/" not in line


def test_source_git_allowlist_is_exactly_the_readable_receipt_subset(tmp_path):
    entries, _ = BUNDLE.load_entries(REPO, tmp_path)
    expected = {
        name
        for name in entries
        if "/headers/" not in name
        and "/metadata/" not in name
        and not name.endswith("/model.safetensors.index.json")
    }
    allowed = {
        line[2:]
        for line in (REPO / "sources/.gitignore").read_text().splitlines()
        if line.startswith("!/") and line not in {"!/.gitignore", "!/README.md"}
    }
    assert len(expected) == 213  # Original inventory remains unchanged.
    supplement = json.loads((REPO / "evals/m2/kda_producer_sources.json").read_bytes())
    extra = {
        "runtimes/vllm/" + supplement["runtime_commit"] + "/" + r["path"]
        for r in supplement["files"]
    }
    assert len(expected | extra) == 231  # C7 inventory remains unchanged.
    c8 = json.loads((REPO / "evals/m2/activation_sources.json").read_bytes())
    precision = {"runtimes/vllm/" + c8["commit"] + "/" + r["path"] for r in c8["files"]}
    assert len(expected | extra | precision) == 241  # C8 inventory remains unchanged.
    c9 = json.loads((REPO / "evals/m2/attnres_sources.json").read_bytes())
    attnres = {"runtimes/vllm/" + c9["commit"] + "/" + r["path"] for r in c9["files"]}
    assert len(expected | extra | precision | attnres) == 244
    c10 = json.loads((REPO / "evals/m2/mlp_sources.json").read_bytes())
    mlp = {"runtimes/vllm/" + c10["commit"] + "/" + r["path"] for r in c10["files"]}
    assert len(expected | extra | precision | attnres | mlp) == 250
    c11 = json.loads((REPO / "evals/m2/loading_sources.json").read_bytes())
    loading = {"runtimes/vllm/" + c11["commit"] + "/" + r["path"] for r in c11["files"]}
    assert len(expected | extra | precision | attnres | mlp | loading) == 255
    c12 = json.loads((REPO / "evals/m2/expert_sources.json").read_bytes())
    expert = {"runtimes/vllm/" + c12["commit"] + "/" + r["path"] for r in c12["files"]}
    c13 = json.loads((REPO / "evals/m2/tail_sources.json").read_bytes())
    tail = {"runtimes/vllm/" + c13["commit"] + "/" + r["path"] for r in c13["files"]}
    c14 = json.loads((REPO / "evals/m2/dispatch_sources.json").read_bytes())
    dispatch = {"runtimes/vllm/" + c14["commit"] + "/" + r["path"] for r in c14["files"]}
    c15 = json.loads((REPO / "evals/m2/trtllm_sources.json").read_bytes())
    trtllm = {"runtimes/vllm/" + c15["commit"] + "/" + r["path"] for r in c15["files"]}
    c17 = json.loads((REPO / "evals/m2/router_sources.json").read_bytes())
    router = {"runtimes/vllm/" + c17["commit"] + "/" + r["path"] for r in c17["files"]}
    c18 = json.loads((REPO / "evals/m2/expert_gate_sources.json").read_bytes())
    gates = {"runtimes/vllm/" + c18["commit"] + "/" + r["path"] for r in c18["files"]}
    c19 = json.loads((REPO / "evals/m2/remaining_expert_sources.json").read_bytes())
    remaining = {"runtimes/vllm/" + c19["commit"] + "/" + r["path"] for r in c19["files"]}
    c20 = json.loads((REPO / "evals/m2/prepare_finalize_sources.json").read_bytes())
    prepare = {"runtimes/vllm/" + c20["commit"] + "/" + r["path"] for r in c20["files"]}
    c21 = json.loads((REPO / "evals/m2/reduction_sources.json").read_bytes())
    reduction = {"runtimes/vllm/" + c21["commit"] + "/" + r["path"] for r in c21["files"]}
    c22 = json.loads((REPO / "evals/m2/native_boundary_sources.json").read_bytes())
    native = {"runtimes/vllm/" + c22["commit"] + "/" + r["path"] for r in c22["files"]}
    f01_linear = json.loads((REPO / "evals/m2/linear_path_sources.json").read_bytes())
    lowering = json.loads((REPO / "evals/m2/lowering_sources.json").read_bytes())
    mla = json.loads((REPO / "evals/m2/mla_sources.json").read_bytes())
    selector = {"runtimes/vllm/" + mla["commit"] + "/" + r["path"] for r in mla["files"]}
    memory = json.loads((REPO / "evals/m2/mla_memory_sources.json").read_bytes())
    gated = json.loads((REPO / "evals/m2/gated_norm_sources.json").read_bytes())
    gated_files = {"runtimes/vllm/" + gated["commit"] + "/" + r["path"] for r in gated["files"]}
    kernel = json.loads((REPO / "evals/m2/routing_kernel_sources.json").read_bytes())
    kernel_files = {"runtimes/vllm/" + kernel["commit"] + "/" + r["path"] for r in kernel["files"]}
    memory_files = {"runtimes/vllm/" + memory["commit"] + "/" + r["path"] for r in memory["files"]}
    compiler = {"runtimes/vllm/" + lowering["commit"] + "/" + r["path"] for r in lowering["files"]}
    linear = {
        "runtimes/vllm/" + f01_linear["commit"] + "/" + r["path"] for r in f01_linear["files"]
    }
    output = json.loads((REPO / "evals/m2/output_sources.json").read_bytes())
    deps = json.loads((REPO / "evals/m2/output_dependencies.json").read_bytes())
    output_files = {"runtimes/vllm/" + output["commit"] + "/" + r["path"] for r in output["files"]}
    output_files.update(r["path"] for r in deps["files"])
    layout_files = set()
    for name in (
        "expert_layout",
        "marlin_native",
        "expert_padding",
        "ordinary_layout",
        "hybrid_pool",
        "addressing",
        "mla_activation",
        "expert_compute",
        "ffn_situ",
    ):
        record = json.loads((REPO / f"evals/m2/{name}_sources.json").read_bytes())
        layout_files.update(
            "runtimes/vllm/" + record["commit"] + "/" + r["path"] for r in record["files"]
        )
    merge = json.loads((REPO / "evals/m2/torch_merge_sources.json").read_bytes())
    f01_torch = json.loads((REPO / "evals/m2/torch_linear_sources.json").read_bytes())
    cuda_mm = json.loads((REPO / "evals/m2/torch_cuda_mm_sources.json").read_bytes())
    assert cuda_mm["commit"] == merge["commit"] == f01_torch["commit"]
    torch = {
        "runtimes/pytorch/" + f01_torch["commit"] + "/" + r["path"]
        for r in f01_torch["files"] + merge["files"] + cuda_mm["files"]
    }
    assert (
        expected
        | extra
        | precision
        | attnres
        | mlp
        | loading
        | expert
        | tail
        | dispatch
        | trtllm
        | router
        | gates
        | remaining
        | prepare
        | reduction
        | native
        | linear
        | compiler
        | selector
        | memory_files
        | gated_files
        | kernel_files
        | output_files
        | layout_files
        | torch
    ) == allowed
    assert len(allowed) == 362
    # Text membership alone misses later wildcard rules overriding negations.
    actual = git_ignore_patterns(["sources/" + name for name in allowed])
    assert len(actual) == len(allowed)
    assert all(pattern.startswith("!") for pattern in actual.values())


def git_ignore_patterns(paths):
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin", "-z", "-v"],
        input="\0".join(paths).encode() + b"\0",
        cwd=REPO,
        capture_output=True,
        check=False,
    )
    assert result.returncode in {0, 1}, result.stderr
    fields = result.stdout.decode().rstrip("\0").split("\0")
    assert len(fields) % 4 == 0
    return {fields[i + 3]: fields[i + 2] for i in range(0, len(fields), 4)}


def test_git_exposes_readable_sources_but_not_large_metadata(tmp_path):
    entries, _ = BUNDLE.load_entries(REPO, tmp_path)
    paths = ["sources/" + name for name in entries]
    patterns = git_ignore_patterns(paths)
    assert set(patterns) == set(paths)
    exposed = {name for name, pattern in patterns.items() if pattern.startswith("!")}
    assert len(exposed) == 213
    for name in paths:
        bulky = (
            "/headers/" in name
            or "/metadata/" in name
            or name.endswith("/model.safetensors.index.json")
        )
        assert (name in exposed) != bulky


def test_git_keeps_unknown_sources_and_local_sensitive_files_ignored():
    paths = [
        "sources/models/future/model/config.json",
        "sources/runtimes/vllm/new-snapshot/unknown.py",
        "sources/models/moonshotai/Kimi-K3/c7945ea0e737dcaddd22c68ddb7639b1407c081c/.env",
        "sources/private/unlisted.txt",
        ".env",
        "credentials/token.json",
        "data/private/request.json",
        "outputs/private/request.json",
        "outputs/shared-report.html",
        ".venv/lib/test.py",
        ".browser-venv/lib/test.py",
        ".local-tools/browser/test",
        "repro/local/wheelhouse/package.whl",
    ]
    patterns = git_ignore_patterns(paths)
    assert set(patterns) == set(paths)
    assert all(not pattern.startswith("!") for pattern in patterns.values())


def test_git_preserves_upstream_bytes_without_weakening_project_checks():
    base = "sources/models/moonshotai/Kimi-K3/c7945ea0e737dcaddd22c68ddb7639b1407c081c/"
    paths = [base + "LICENSE", base + "configuration_kimi_k3.py", base + "config.json"]
    paths.append("src/model2hardware/contracts.py")
    result = subprocess.run(
        ["git", "check-attr", "-z", "text", "whitespace", "--", *paths],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    fields = result.stdout.decode().rstrip("\0").split("\0")
    values = {(fields[i], fields[i + 1]): fields[i + 2] for i in range(0, len(fields), 3)}
    for name in paths[:3]:
        assert values[name, "text"] == "unset"
    for name in paths[:2]:
        assert values[name, "whitespace"] == "unset"
    assert values[paths[2], "whitespace"] == "unspecified"
    assert values[paths[3], "whitespace"] == "unspecified"
