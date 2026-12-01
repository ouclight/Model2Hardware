import importlib.util
import json
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]
SPEC = importlib.util.spec_from_file_location(
    "check_environment", REPO / "scripts/check_environment.py"
)
assert SPEC is not None and SPEC.loader is not None
CHECKER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECKER)


def test_project_limits_supported_python():
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert config["project"]["requires-python"] == ">=3.12,<3.13"


def test_dev_install_includes_offline_build_tools():
    config = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert set(config["build-system"]["requires"]) <= set(
        config["project"]["optional-dependencies"]["dev"]
    )


def test_isolated_project_interpreter_passes(tmp_path):
    assert CHECKER.interpreter_issues((3, 12), tmp_path / ".venv", tmp_path, False) == []


@pytest.mark.parametrize("version", [(3, 8), (3, 11), (3, 13)])
def test_wrong_python_rejected(tmp_path, version):
    assert CHECKER.interpreter_issues(version, tmp_path / ".venv", tmp_path, False)


def test_wrong_environment_rejected(tmp_path):
    assert CHECKER.interpreter_issues((3, 12), tmp_path / "base", tmp_path, False)
    assert CHECKER.interpreter_issues((3, 12), tmp_path / ".venv", tmp_path, True)


@pytest.mark.parametrize(
    "requirement,installed",
    [
        ("pytest==8.4.2", "8.3.5"),
        ("pytest==8.4.2", None),
        ("pytest>=8", "8.4.2"),
    ],
)
def test_missing_or_drifting_dependency(requirement, installed):
    assert CHECKER.requirement_issue(requirement, installed)


def test_matching_dependency():
    assert CHECKER.requirement_issue("pytest==8.4.2", "8.4.2") is None


def test_workspace_ide_config_uses_project_env():
    config = json.loads((REPO / ".vscode/settings.json").read_text(encoding="utf-8"))
    assert config["python.defaultInterpreterPath"] == "${workspaceFolder}/.venv"
    assert config["python.testing.pytestEnabled"] is True
    assert config["python.testing.unittestEnabled"] is False
