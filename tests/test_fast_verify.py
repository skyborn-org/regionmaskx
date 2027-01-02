"""Offline unit tests for tools/fast_verify.py diff-aware CI routing."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest

sys.dont_write_bytecode = True

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load_fast_verify():
    path = REPO_ROOT / "tools" / "fast_verify.py"
    spec = importlib.util.spec_from_file_location("regionmaskx_fast_verify", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["regionmaskx_fast_verify"] = mod
    spec.loader.exec_module(mod)
    return mod


fast_verify = _load_fast_verify()


@pytest.mark.parametrize(
    "trigger_path", ["tools/fast_verify.py", "pyproject.toml", "clippy.toml", "deny.toml"]
)
def test_global_trigger_files_route_to_full_rust_verification(trigger_path: str) -> None:
    assert trigger_path in fast_verify.GLOBAL_TRIGGER_GLOBS

    plan = fast_verify.build_verification_plan(
        [trigger_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    expected_crates = tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert plan.tier == "L2"
    assert plan.rust_quality
    assert plan.rust_test
    assert plan.rust_crates == expected_crates
    assert plan.clippy_targets == expected_crates
    assert plan.rust_test_args == "--workspace --exclude regionmaskx-py"
    assert plan.type_check
    assert plan.python_test
    assert plan.docs_build
    assert not plan.full_ci
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


@pytest.mark.parametrize(
    ("changed_path", "expect_docs_build"),
    [
        ("tools/fast_verify.py", True),
        ("pyproject.toml", True),
        ("tools/check_contrast.py", True),
        ("tools/check_wcag_contrast.py", True),
        ("mkdocs.yml", True),
        ("tools/check_ci_guardrails.py", False),
        ("tests/test_fast_verify.py", False),
        ("LICENSE", False),
    ],
)
def test_docs_build_trigger_and_skip_paths(changed_path: str, expect_docs_build: bool) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.docs_build is expect_docs_build


def test_docs_and_metadata_files_skip_heavy_jobs() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "docs/index.md",
            "README.md",
            "CHANGELOG.md",
            "AGENTS.md",
            "LICENSE",
            "NOTICE",
            ".readthedocs.yaml",
            ".github/PULL_REQUEST_TEMPLATE.md",
            ".github/ISSUE_TEMPLATE/bug_report.yml",
            ".github/release.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert plan.rust_crates == ()
    assert plan.rust_test_args == ""
    assert not plan.type_check
    assert not plan.python_test


@pytest.mark.parametrize("script_path", ["tools/build_docs.py", "tools/check_contrast.py"])
@pytest.mark.parametrize("event_name", ["pull_request", "push"])
def test_docs_helper_scripts_skip_python_and_trigger_docs_build(
    script_path: str,
    event_name: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [script_path],
        event_name=event_name,
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.type_check
    assert not plan.python_test
    assert plan.docs_build


def test_ci_workflow_gates_macos_verify_and_cancels_stale_pushes() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert 'cron: "43 4 * * *"' in ci_text
    assert (
        "cancel-in-progress: ${{ github.event_name == 'pull_request' || github.event_name == 'push' }}"
        in (ci_text)
    )
    macos_section = ci_text.split("  macos-verify:\n", 1)[1].split("  hygiene-check:\n", 1)[0]
    assert "github.event_name == 'schedule'" in macos_section
    assert "github.event_name == 'workflow_dispatch' && inputs.full_matrix" in macos_section
    assert (
        "github.event_name == 'pull_request' && contains(github.event.pull_request.labels.*.name, 'full-ci')"
        in (macos_section)
    )
    assert "continue-on-error" not in macos_section
    assert 'check_job "macos-verify" "conditional" "$RESULT_MACOS_VERIFY"' in ci_text


def test_free_threaded_ci_and_wheel_smoke_tests_configured() -> None:
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "  free-threaded-test:\n" in ci_text
    ft_section = ci_text.split("  free-threaded-test:\n", 1)[1].split("  macos-verify:\n", 1)[0]
    assert 'python-version: ["3.14t"]' in ft_section
    assert "needs.changes.outputs.python_test == 'true'" in ft_section
    assert 'warnings.simplefilter("error", RuntimeWarning)' in ft_section
    assert "sys._is_gil_enabled() is False" in ft_section
    assert "tests/test_free_threading_safety.py" in ft_section
    assert 'check_job "free-threaded-test" "conditional" "$RESULT_FREE_THREADED_TEST"' in ci_text

    wheels_text = (REPO_ROOT / ".github" / "workflows" / "build-wheels.yml").read_text(encoding="utf-8")
    for marker in ("LINUX_314T_OK", "MACOS_314T_OK", "WINDOWS_314T_OK"):
        assert marker in wheels_text
    assert wheels_text.count("sys._is_gil_enabled() is False") >= 3


def test_python_only_edits_route_to_linux_fast_tier() -> None:
    plan = fast_verify.build_verification_plan(
        [
            "src/regionmaskx/__init__.py",
            "tests/test_fast_verify.py",
            "tools/check_ci_guardrails.py",
            ".github/workflows/release.yml",
        ],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L1"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert plan.rust_crates == ()
    assert plan.rust_test_args == ""
    assert plan.type_check
    assert plan.python_test
    assert plan.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert plan.python_matrix == fast_verify.FAST_PYTHON_MATRIX


def test_crate_dependency_closure_routes_downstream_crates_and_python() -> None:
    core_plan = fast_verify.build_verification_plan(
        ["rust/regionmaskx-core/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert core_plan.tier == "L2"
    assert core_plan.rust_quality
    assert core_plan.rust_test
    assert core_plan.rust_crates == ("regionmaskx-core",)
    assert core_plan.rust_test_args == "-p regionmaskx-core"
    assert not core_plan.type_check
    assert core_plan.python_test

    registry_plan = fast_verify.build_verification_plan(
        ["rust/regionmaskx-registry/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert registry_plan.tier == "L2"
    assert registry_plan.rust_quality
    assert registry_plan.rust_test
    assert registry_plan.rust_crates == ("regionmaskx-core", "regionmaskx-registry")
    assert registry_plan.rust_test_args == "-p regionmaskx-core -p regionmaskx-registry"
    assert registry_plan.python_test

    defc_plan = fast_verify.build_verification_plan(
        ["rust/regionmaskx-defc/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert defc_plan.tier == "L2"
    assert defc_plan.rust_quality
    assert defc_plan.rust_test
    assert defc_plan.rust_crates == tuple(sorted(fast_verify.PURE_RUST_CRATES))
    assert defc_plan.rust_test_args == "--workspace --exclude regionmaskx-py"

    py_binding_plan = fast_verify.build_verification_plan(
        ["rust/regionmaskx-py/src/lib.rs"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
    )
    assert py_binding_plan.tier == "L2"
    assert py_binding_plan.rust_quality
    assert not py_binding_plan.rust_test
    assert py_binding_plan.rust_crates == ()
    assert py_binding_plan.clippy_targets == ("regionmaskx-py",)
    assert py_binding_plan.type_check
    assert py_binding_plan.python_test


def test_full_ci_triggers_on_label_push_and_schedule() -> None:
    expected_crates = tuple(sorted(fast_verify.PURE_RUST_CRATES))

    labeled = fast_verify.build_verification_plan(
        ["src/regionmaskx/__init__.py"],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=True,
    )
    assert labeled.full_ci
    assert labeled.use_full_matrix
    assert labeled.tier == "L2"
    assert labeled.rust_quality
    assert labeled.rust_test
    assert labeled.rust_crates == expected_crates
    assert labeled.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert labeled.python_matrix == fast_verify.FULL_PYTHON_MATRIX

    pushed = fast_verify.build_verification_plan(
        ["rust/regionmaskx-core/src/lib.rs"],
        event_name="push",
        repo_private=False,
        input_full_matrix=True,
    )
    assert pushed.full_ci
    assert pushed.use_full_matrix
    assert pushed.rust_crates == expected_crates
    assert pushed.rust_test_args == "--workspace --exclude regionmaskx-py"
    assert pushed.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX

    scheduled = fast_verify.build_verification_plan(
        [],
        event_name="schedule",
        repo_private=False,
        input_full_matrix=False,
    )
    assert scheduled.full_ci
    assert scheduled.use_full_matrix
    assert scheduled.tier == "L2"
    assert scheduled.rust_quality
    assert scheduled.rust_test
    assert scheduled.rust_crates == expected_crates
    assert scheduled.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX

    private_push = fast_verify.build_verification_plan(
        ["rust/regionmaskx-py/src/lib.rs"],
        event_name="push",
        repo_private=True,
        input_full_matrix=False,
    )
    assert private_push.full_ci
    assert not private_push.use_full_matrix
    assert private_push.rust_os_matrix == fast_verify.FAST_RUST_OS_MATRIX
    assert private_push.python_matrix == fast_verify.FAST_PYTHON_MATRIX

    private_dispatch = fast_verify.build_verification_plan(
        [],
        event_name="workflow_dispatch",
        repo_private=True,
        input_full_matrix=True,
    )
    assert private_dispatch.full_ci
    assert private_dispatch.use_full_matrix
    assert private_dispatch.rust_os_matrix == fast_verify.FULL_RUST_OS_MATRIX
    assert private_dispatch.python_matrix == fast_verify.FULL_PYTHON_MATRIX


def test_ci_plan_writes_expected_github_outputs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EVENT_NAME", "pull_request")
    monkeypatch.setenv("REPO_PRIVATE", "false")
    monkeypatch.setenv("INPUT_FULL_MATRIX", "false")
    monkeypatch.setenv("PR_HAS_FULL_CI_LABEL", "false")

    py_out = tmp_path / "github_output_py.txt"
    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(py_out),
            "--files",
            "src/regionmaskx/__init__.py",
        ]
    )
    assert rc == 0
    py_raw = dict(line.split("=", 1) for line in py_out.read_text(encoding="utf-8").splitlines())
    assert py_raw["tier"] == "L1"
    assert py_raw["rust_quality"] == "false"
    assert py_raw["rust_test"] == "false"
    assert py_raw["type_check"] == "true"
    assert py_raw["python_test"] == "true"
    assert py_raw["docs_build"] == "true"
    assert py_raw["full_ci"] == "false"
    assert py_raw["use_full_matrix"] == "false"
    assert json.loads(py_raw["rust_os_matrix"]) == ["ubuntu-24.04"]
    assert json.loads(py_raw["python_matrix"]) == [
        {"os": "ubuntu-24.04", "python-version": "3.12", "full-optional": "true"}
    ]

    fv_out = tmp_path / "github_output_fast_verify.txt"
    rc = fast_verify.main(
        [
            "--ci-plan",
            "--github-output",
            str(fv_out),
            "--files",
            "tools/fast_verify.py",
        ]
    )
    assert rc == 0
    fv_raw = dict(line.split("=", 1) for line in fv_out.read_text(encoding="utf-8").splitlines())
    assert fv_raw["tier"] == "L2"
    assert fv_raw["rust_quality"] == "true"
    assert fv_raw["rust_test"] == "true"
    assert fv_raw["docs_build"] == "true"
    assert json.loads(fv_raw["rust_crates"]) == sorted(fast_verify.PURE_RUST_CRATES)
    assert fv_raw["rust_test_args"] == "--workspace --exclude regionmaskx-py"


def test_hygiene_and_rust_quality_commands_match_ci() -> None:
    hygiene_cmds = [
        spec.format_display()
        for spec in fast_verify.build_hygiene_commands(
            base_ref="",
            include_actionlint=True,
            require_actionlint=True,
        )
    ]
    assert any("ruff check --no-cache src tests tools" in cmd for cmd in hygiene_cmds)
    assert any("ruff format --check --no-cache src tests tools" in cmd for cmd in hygiene_cmds)
    assert any("--python-version 3.10" in cmd and "src/regionmaskx tools" in cmd for cmd in hygiene_cmds)
    assert any("--python-version 3.12" in cmd and "src/regionmaskx tools" in cmd for cmd in hygiene_cmds)
    assert any(cmd == "actionlint" for cmd in hygiene_cmds)
    assert any(
        "tools/check_ci_guardrails.py" in cmd and "--cpd --cpd-threshold 2.0" in cmd for cmd in hygiene_cmds
    )

    rust_cmds = [spec.format_display() for spec in fast_verify.build_rust_quality_commands()]
    assert any("cargo fmt --all -- --check" in cmd for cmd in rust_cmds)
    assert any("cargo doc --workspace --exclude regionmaskx-py --no-deps" in cmd for cmd in rust_cmds)
    assert any("cargo clippy --workspace --all-features --lib --bins" in cmd for cmd in rust_cmds)


@pytest.mark.parametrize(
    ("changed_path", "expect_contrast", "expect_tier"),
    [
        ("docs/tokens.css", True, "docs"),
        ("docs/index.html", True, "docs"),
        ("tools/check_contrast.py", True, "docs"),
        ("tools/check_wcag_contrast.py", True, "L1"),
        ("src/regionmaskx/core/__init__.py", True, "L1"),
        ("src/regionmaskx/defined.py", True, "L1"),
        ("tools/fast_verify.py", True, "L2"),
        ("README.md", False, "docs"),
        ("src/regionmaskx/__init__.py", False, "L1"),
        ("rust/regionmaskx-core/src/lib.rs", False, "L2"),
    ],
)
def test_contrast_check_routing_and_local_commands(
    changed_path: str,
    expect_contrast: bool,
    expect_tier: str,
) -> None:
    plan = fast_verify.build_verification_plan(
        [changed_path],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == expect_tier
    assert plan.contrast_check is expect_contrast
    assert plan.to_dict()["contrast_check"] is expect_contrast
    assert "contrast_check" not in plan.to_github_outputs()

    commands = fast_verify.build_local_commands(
        plan,
        base_ref="",
        skip_rust=True,
        run_pytest=False,
    )
    contrast_cmd = [sys.executable, "-B", "tools/check_contrast.py"]
    assert (contrast_cmd in commands) is expect_contrast
    if expect_tier == "docs":
        assert commands == ([contrast_cmd] if expect_contrast else [])


def test_empty_changed_files_fallback_enables_contrast_check() -> None:
    plan = fast_verify.build_verification_plan(
        [],
        event_name="pull_request",
        repo_private=False,
        input_full_matrix=False,
        pr_has_full_ci_label=False,
    )
    assert plan.tier == "L2"
    assert plan.contrast_check is True
    commands = fast_verify.build_local_commands(plan, base_ref="", skip_rust=True, run_pytest=False)
    assert [sys.executable, "-B", "tools/check_contrast.py"] in commands
