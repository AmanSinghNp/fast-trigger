from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


@pytest.fixture(scope="module")
def ci():
    return yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))


def _triggers(doc):
    # PyYAML parses the bare key "on" as the boolean True (YAML 1.1).
    return doc.get("on", doc.get(True))


def _run_steps(job):
    return [step["run"] for step in job["steps"] if "run" in step]


def test_only_ci_workflow_is_present():
    assert sorted(p.name for p in WORKFLOWS.iterdir()) == ["ci.yml"]


def test_triggers_on_push_and_pull_request(ci):
    triggers = _triggers(ci)
    assert set(triggers) == {"push", "pull_request"}
    assert triggers["push"]["branches"] == ["main", "master"]


def test_single_job_on_every_supported_system_and_python(ci):
    assert list(ci["jobs"]) == ["lint-and-test"]
    job = ci["jobs"]["lint-and-test"]
    assert job["runs-on"] == "${{ matrix.os }}"
    systems = ["ubuntu-latest", "macos-latest", "windows-latest"]
    assert job["strategy"]["matrix"]["os"] == systems
    assert job["strategy"]["matrix"]["python-version"] == ["3.12", "3.13"]


def test_installs_package_with_dev_and_test_extras(ci):
    install = _run_steps(ci["jobs"]["lint-and-test"])[0]
    assert 'pip install -e ".[dev,test]"' in install


def test_dev_checks_and_tests_run_in_order(ci):
    runs = _run_steps(ci["jobs"]["lint-and-test"])
    assert runs[1:] == [
        "ruff check src tests",
        "ruff format --check src tests",
        "mypy",
        "python -m pytest -q tests",
    ]


def test_no_release_wheel_sanitizer_or_quality_jobs(ci):
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8").lower()
    for word in ("release", "wheel", "sanitizer", "cibuildwheel", "pre-commit", "ctest"):
        assert word not in text
