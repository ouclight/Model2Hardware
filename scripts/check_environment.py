"""Offline development preflight; inspect metadata, never read secrets or upstream code."""

import importlib.metadata
import importlib.util
import json
import platform
import shutil
import site
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def interpreter_issues(
    version: tuple[int, int], prefix: Path, repo: Path, user_site_enabled: bool
) -> list[str]:
    issues = []
    if version != (3, 12):
        issues.append("Use Python 3.12 via .venv/bin/python, not the shell's default Python.")
    if prefix.resolve() != (repo / ".venv").resolve():
        issues.append("Use this repository's .venv; do not install project packages in Conda base.")
    if user_site_enabled:
        issues.append("User site packages are enabled; recreate an isolated project .venv.")
    return issues


def requirement_issue(requirement: str, installed: str | None) -> str | None:
    name, separator, expected = requirement.partition("==")
    if not separator or not name or not expected:
        return "Preflight expects exact direct/build dependency pins in pyproject.toml."
    if installed is None:
        return f"Missing {name}; install the project's dev and build dependencies in .venv."
    if installed != expected:
        return f"{name}: expected {expected}, installed {installed}."
    return None


def check(repo: Path = REPO) -> dict[str, object]:
    config = tomllib.loads((repo / "pyproject.toml").read_text(encoding="utf-8"))
    errors = interpreter_issues(
        sys.version_info[:2], Path(sys.prefix), repo, bool(site.ENABLE_USER_SITE)
    )
    requirements = (
        config["project"]["dependencies"]
        + config["project"]["optional-dependencies"]["dev"]
        + config["build-system"]["requires"]
    )
    for requirement in requirements:
        name = requirement.partition("==")[0]
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed = None
        issue = requirement_issue(requirement, installed)
        if issue:
            errors.append(issue)

    try:
        distribution = importlib.metadata.distribution("model2hardware")
        if distribution.version != config["project"]["version"]:
            errors.append("Project package version is stale; reinstall this checkout in .venv.")
        recorded_python = distribution.metadata.get("Requires-Python", "")
        if set(recorded_python.replace(" ", "").split(",")) != set(
            config["project"]["requires-python"].replace(" ", "").split(",")
        ):
            errors.append(
                "Installed Python requirement is stale; reinstall this checkout in .venv."
            )
    except importlib.metadata.PackageNotFoundError:
        errors.append("Project is not installed; run .venv/bin/python -m pip install -e '.[dev]'.")

    spec = importlib.util.find_spec("model2hardware")
    expected_source = repo / "src/model2hardware/__init__.py"
    if (
        spec is None
        or spec.origin is None
        or Path(spec.origin).resolve() != expected_source.resolve()
    ):
        errors.append("model2hardware is not imported from this checkout's src directory.")

    try:
        pip_check = subprocess.run(
            [sys.executable, "-m", "pip", "--disable-pip-version-check", "--no-cache-dir", "check"],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if pip_check.returncode:
            errors.append("pip check failed; run it explicitly to inspect dependency conflicts.")
    except (OSError, subprocess.TimeoutExpired):
        errors.append("pip check could not finish; inspect the project interpreter and pip.")

    output_root = repo / "outputs/preflight"
    try:
        output_root.mkdir(parents=True, exist_ok=True)
        # This is only our disposable write probe, never existing analysis/user files.
        with tempfile.TemporaryFile(dir=output_root) as probe:
            probe.write(b"model2hardware environment check\n")
            probe.flush()
    except OSError:
        errors.append("Cannot write generated files under outputs/preflight.")

    disk = shutil.disk_usage(repo)
    warnings = []
    if disk.used / disk.total >= 0.9:
        warnings.append("Filesystem is over 90% used. Monitor space; do not download full weights.")
    packages = sorted(
        (
            {"name": dist.metadata.get("Name", "unknown"), "version": dist.version}
            for dist in importlib.metadata.distributions()
        ),
        key=lambda record: record["name"].casefold(),
    )
    return {
        "status": "ready" if not errors else "blocked",
        "scope": "development_environment_only",
        "python": platform.python_version(),
        "executable": sys.executable,
        "base_prefix": sys.base_prefix,
        "user_site_enabled": site.ENABLE_USER_SITE,
        "packages": packages,
        "disk_free_bytes": disk.free,
        "warnings": warnings,
        "errors": errors,
    }


def main() -> int:
    report = check()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if report["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
