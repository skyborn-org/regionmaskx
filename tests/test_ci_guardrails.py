"""Tests for CI routing planner and repository architectural guardrails."""

from __future__ import annotations

import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import check_ci_guardrails as guardrails  # noqa: E402
import fast_verify  # noqa: E402


def test_fast_verify_docs_only_pr():
    plan = fast_verify.build_verification_plan(
        ["README.md", "docs/index.html", "docs/atlas.html"],
        event_name="pull_request",
    )
    assert plan.tier == "docs"
    assert not plan.rust_quality
    assert not plan.rust_test
    assert not plan.type_check
    assert not plan.python_test
    assert plan.docs_build
    assert not plan.full_ci

    meta_plan = fast_verify.build_verification_plan(
        ["LICENSE", "NOTICE", ".github/release.yml"],
        event_name="pull_request",
    )
    assert meta_plan.tier == "docs"
    assert not meta_plan.docs_build

    build_docs_plan = fast_verify.build_verification_plan(
        ["tools/build_docs.py"],
        event_name="pull_request",
    )
    assert build_docs_plan.docs_build


def test_fast_verify_single_crate_core_and_defc():
    plan_core = fast_verify.build_verification_plan(
        ["rust/regionmaskx-core/src/reduce.rs"],
        event_name="pull_request",
    )
    assert plan_core.tier == "L2"
    assert plan_core.rust_quality
    assert plan_core.rust_test
    assert plan_core.rust_crates == ("regionmaskx-core",)
    assert plan_core.rust_test_args == "-p regionmaskx-core"
    assert plan_core.python_test
    assert not plan_core.type_check
    assert not plan_core.docs_build

    plan_defc = fast_verify.build_verification_plan(
        ["rust/regionmaskx-defc/src/lib.rs"],
        event_name="pull_request",
    )
    assert plan_defc.rust_crates == (
        "regionmaskx-core",
        "regionmaskx-defc",
        "regionmaskx-registry",
    )
    assert plan_defc.rust_test_args == "--workspace --exclude regionmaskx-py"


def test_fast_verify_python_only_and_full_ci_escalation():
    plan_py = fast_verify.build_verification_plan(
        ["src/regionmaskx/core/__init__.py"],
        event_name="pull_request",
    )
    assert plan_py.tier == "L1"
    assert not plan_py.rust_quality
    assert not plan_py.rust_test
    assert plan_py.type_check
    assert plan_py.python_test
    assert plan_py.docs_build
    assert plan_py.rust_os_matrix == ("ubuntu-24.04",)
    assert len(plan_py.python_matrix) == 1

    plan_label = fast_verify.build_verification_plan(
        ["src/regionmaskx/core/__init__.py"],
        event_name="pull_request",
        pr_has_full_ci_label=True,
    )
    assert plan_label.full_ci
    assert plan_label.rust_quality
    assert plan_label.rust_test
    assert plan_label.docs_build
    assert plan_label.rust_os_matrix == ("ubuntu-24.04", "windows-latest")
    assert len(plan_label.python_matrix) == 4
    assert all(entry["os"] in {"ubuntu-24.04", "windows-latest"} for entry in plan_label.python_matrix)

    plan_main = fast_verify.build_verification_plan(
        ["README.md"],
        event_name="push",
    )
    assert plan_main.full_ci
    assert plan_main.docs_build
    assert plan_main.rust_os_matrix == ("ubuntu-24.04", "windows-latest")

    plan_push_rust = fast_verify.build_verification_plan(
        ["rust/regionmaskx-core/src/reduce.rs"],
        event_name="push",
    )
    assert plan_push_rust.docs_build

    plan_dispatch = fast_verify.build_verification_plan(
        ["rust/regionmaskx-core/src/reduce.rs"],
        event_name="workflow_dispatch",
        input_full_matrix=False,
    )
    assert plan_dispatch.docs_build


def test_guardrails_repo_clean_and_rules_enforced(tmp_path: pathlib.Path):
    assert guardrails.scan_privacy_and_local_paths(REPO_ROOT) == []
    assert guardrails.scan_lazy_imports(REPO_ROOT) == []
    assert guardrails.scan_internal_lib_helper_names(REPO_ROOT) == []
    assert guardrails.scan_rust_allow_attributes(REPO_ROOT) == []

    lazy_errs = guardrails.check_lazy_imports_source("import xarray as xr\n", "src/regionmaskx/demo.py")
    assert len(lazy_errs) == 1

    allow_src = (
        "// Do not use #[allow(clippy::too_many_arguments)] in comments\n"
        '#[expect(clippy::too_many_arguments, reason = "public API")]\n'
        "#[allow(clippy::too_many_arguments)]\n"
        "#![allow(unused_variables)]\n"
    )
    allow_errs = guardrails.check_rust_allow_attributes_source(allow_src, "rust/demo/src/lib.rs")
    assert len(allow_errs) == 2
    assert all('#[expect(..., reason = "...")]' in err for err in allow_errs)

    fake_rs = tmp_path / "rust" / "demo" / "src" / "lib.rs"
    fake_rs.parent.mkdir(parents=True)
    fake_rs.write_text("#[allow(clippy::type_complexity)]\npub fn f() {}\n", encoding="utf-8")
    ws_errs = guardrails.scan_rust_allow_attributes(tmp_path)
    assert len(ws_errs) == 1
    assert "rust/demo/src/lib.rs:1:" in ws_errs[0]

    diff_allow_err = guardrails.check_diff_added_line(
        "rust/regionmaskx-core/src/lib.rs", "10", "#[allow(clippy::unwrap_used)]"
    )
    assert diff_allow_err is not None
    diff_bare_allow_err = guardrails.check_diff_added_line(
        "rust/regionmaskx-core/src/lib.rs", "11", "#[allow(clippy::too_many_arguments)]"
    )
    assert diff_bare_allow_err is not None
    assert '#[expect(..., reason = "...")]' in diff_bare_allow_err
    assert (
        guardrails.check_diff_added_line(
            "rust/regionmaskx-core/src/lib.rs",
            "11",
            '#[expect(clippy::too_many_arguments, reason = "flat grid parameters")]',
        )
        is None
    )
    diff_dead_err = guardrails.check_diff_added_line(
        "rust/regionmaskx-core/src/lib.rs", "12", "#[allow(dead_code)]"
    )
    assert diff_dead_err is not None
    diff_local_err = guardrails.check_diff_added_line(
        "src/regionmaskx/demo.py", "5", 'PATH = "/' + 'Users/example/data"'
    )
    assert diff_local_err is not None


def test_fast_verify_hygiene_and_rust_quality_match_ci():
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
    assert any(cmd == "cargo fmt --all -- --check" for cmd in rust_cmds)
    assert any(
        "RUSTDOCFLAGS='-D warnings'" in cmd
        and "cargo doc --workspace --exclude regionmaskx-py --no-deps" in cmd
        for cmd in rust_cmds
    )
    assert any("--all-features --all-targets" in cmd for cmd in rust_cmds)
    assert any("--no-default-features --lib --bins" in cmd for cmd in rust_cmds)
