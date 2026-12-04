"""Selected review delivery must work without local outputs or model caches."""

import hashlib
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).parents[1]
HTML = "previews/kimi3-decode.html"


def test_preview_bytes_match_checksum_and_readme():
    checksum = (REPO / "previews/SHA256SUMS").read_text(encoding="utf-8")
    match = re.fullmatch(r"([0-9a-f]{64})  previews/kimi3-decode\.html\n", checksum)
    assert match is not None
    path = REPO / HTML
    assert path.is_file() and not path.is_symlink()
    with path.open("rb") as stream:
        assert stream.read(15).lower() == b"<!doctype html>"
        stream.seek(0)
        assert hashlib.file_digest(stream, "sha256").hexdigest() == match[1]
    readme = (REPO / "previews/README.md").read_text(encoding="utf-8")
    assert match[1] in readme
    assert f"{path.stat().st_size} B" in readme


def test_preview_git_allowlist_excludes_other_reports_and_private_files():
    allowed = {HTML, "previews/README.md", "previews/SHA256SUMS"}
    blocked = {
        "previews/another-report.html",
        "previews/analysis.json",
        "previews/nodes.csv",
        "previews/review.png",
        "previews/nested/report.html",
        "previews/.env",
        "previews/credentials/token.json",
        "previews/private/request.json",
        "outputs/shared-report.html",
        "outputs/private/request.json",
        "temp/report.html",
        "temp/kimi3_decode_m3a_arrows.html",
    }
    paths = sorted(allowed | blocked)
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin", "-z", "-v"],
        input="\0".join(paths).encode() + b"\0",
        cwd=REPO,
        check=False,
        capture_output=True,
    )
    assert result.returncode in {0, 1}, result.stderr
    fields = result.stdout.decode().rstrip("\0").split("\0")
    assert len(fields) % 4 == 0
    patterns = {fields[i + 3]: fields[i + 2] for i in range(0, len(fields), 4)}
    assert set(patterns) == set(paths)
    assert {path for path, pattern in patterns.items() if pattern.startswith("!")} == allowed
    rules = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert {rule[2:] for rule in rules if rule.startswith("!/previews/")} == allowed


def test_preview_git_attributes_preserve_export_bytes():
    result = subprocess.run(
        ["git", "check-attr", "-z", "text", "diff", "--", HTML],
        cwd=REPO,
        check=True,
        capture_output=True,
    )
    fields = result.stdout.decode().rstrip("\0").split("\0")
    values = {fields[i + 1]: fields[i + 2] for i in range(0, len(fields), 3)}
    assert values == {"text": "unset", "diff": "unset"}
