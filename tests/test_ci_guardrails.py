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
    assert plan_label.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")
    assert len(plan_label.python_matrix) == 5
    assert all(
        entry["os"] in {"ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest"}
        for entry in plan_label.python_matrix
    )
    assert {
        "os": "ubuntu-24.04-arm",
        "python-version": "3.12",
        "full-optional": "false",
    } in plan_label.python_matrix

    plan_main = fast_verify.build_verification_plan(
        ["README.md"],
        event_name="push",
    )
    assert plan_main.full_ci
    assert plan_main.docs_build
    assert plan_main.rust_os_matrix == ("ubuntu-24.04", "ubuntu-24.04-arm", "windows-latest")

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
    assert all("--base-ref" not in cmd for cmd in hygiene_cmds)

    rust_cmds = [spec.format_display() for spec in fast_verify.build_rust_quality_commands()]
    assert any(cmd == "cargo fmt --all -- --check" for cmd in rust_cmds)
    assert any(
        "RUSTDOCFLAGS='-D warnings'" in cmd
        and "cargo doc --workspace --exclude regionmaskx-py --no-deps" in cmd
        for cmd in rust_cmds
    )
    assert any("--all-features --all-targets" in cmd for cmd in rust_cmds)
    assert any("--no-default-features --lib --bins" in cmd for cmd in rust_cmds)


def test_hygiene_base_ref_forwarding_and_ci_non_pr_fallback():
    def _guardrail_argv(base_ref: str) -> tuple[str, ...]:
        specs = fast_verify.build_hygiene_commands(base_ref=base_ref, include_actionlint=False)
        return next(spec.argv for spec in specs if "tools/check_ci_guardrails.py" in spec.argv)

    head_argv = _guardrail_argv("HEAD")
    assert head_argv[head_argv.index("--base-ref") + 1] == "HEAD"
    assert "--base-ref" not in _guardrail_argv("")
    assert "--base-ref" not in _guardrail_argv("refs/heads/nonexistent-base-ref-check")

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    hygiene_block = ci_text.split("\n  hygiene-check:\n", 1)[1].split("\n  docs-build:\n", 1)[0]
    assert "BEFORE_SHA: ${{ github.event.before }}" in hygiene_block
    assert 'BASE="origin/${BASE_REF}"' in hygiene_block
    assert 'BASE="${BEFORE_SHA}"' in hygiene_block
    assert 'BASE="HEAD~1"' in hygiene_block
    assert 'git rev-parse --verify --quiet "${BASE}"' in hygiene_block
    assert 'ARGS+=(--base-ref "${BASE}")' in hygiene_block


def test_workflow_hardening_guardrails():
    assert guardrails.scan_workflow_pinning(REPO_ROOT) == []

    missing_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n  publish:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: echo ok\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in missing_timeout)

    step_only_timeout = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  publish:\n"
        "    runs-on: ubuntu-24.04\n"
        "    steps:\n"
        "      - run: echo ok\n"
        "        timeout-minutes: 5\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("timeout-minutes" in e and "publish" in e for e in step_only_timeout)

    floating_ubuntu = guardrails.check_workflow_pinning_source(
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    timeout-minutes: 10\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("ubuntu-latest" in e for e in floating_ubuntu)

    bare_docker_pull = guardrails.check_workflow_pinning_source(
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 10\n"
        "    steps:\n"
        "      - run: |\n"
        '          docker pull "$IMAGE"\n',
        ".github/workflows/build-wheels.yml",
    )
    assert any("docker pull" in e for e in bare_docker_pull)

    missing_labeled = guardrails.check_workflow_pinning_source(
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n",
        ".github/workflows/build-wheels.yml",
    )
    assert any("labeled" in e for e in missing_labeled)

    valid_flow = (
        "on:\n"
        "  pull_request:\n"
        "    branches: [main]\n"
        "    types: [opened, synchronize, reopened, labeled]\n"
        "jobs:\n"
        "  build_linux:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 45\n"
        "    steps:\n"
        "      - run: |\n"
        "          for attempt in 1 2 3; do\n"
        '            if docker pull "$IMAGE"; then\n'
        "              break\n"
        "            fi\n"
        "            sleep $((attempt * 5))\n"
        "          done\n"
        "  build_windows:\n"
        "    runs-on: windows-latest\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_flow, ".github/workflows/build-wheels.yml") == []

    valid_block = (
        "on:\n"
        "  pull_request:\n"
        "    types:\n"
        "      - opened\n"
        "      - labeled\n"
        "jobs:\n"
        "  build_macos:\n"
        "    if: contains(github.event.pull_request.labels.*.name, 'full-ci')\n"
        "    runs-on: macos-15\n"
        "    timeout-minutes: 45\n"
    )
    assert guardrails.check_workflow_pinning_source(valid_block, ".github/workflows/build-wheels.yml") == []


def test_pyproject_sdist_readme_exclusion_guardrail() -> None:
    assert guardrails.scan_pyproject_sdist(REPO_ROOT) == []

    wildcard_conflict = (
        '[project]\nname = "regionmaskx"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["docs/**", "*.md"]\n'
    )
    errs = guardrails.check_pyproject_sdist_source(wildcard_conflict)
    assert len(errs) == 1 and "*.md" in errs[0] and "README.md" in errs[0]

    direct_conflict = (
        '[project]\nname = "regionmaskx"\nreadme = { file = "README.md", content-type = "text/markdown" }\n'
        '[tool.maturin]\nexclude = ["README.md", "**/*.md"]\n'
    )
    errs_direct = guardrails.check_pyproject_sdist_source(direct_conflict)
    assert len(errs_direct) == 2

    clean = (
        '[project]\nname = "regionmaskx"\nreadme = "README.md"\n'
        '[tool.maturin]\nexclude = ["docs/**", "AGENTS.md", "CHANGELOG.md"]\n'
    )
    assert guardrails.check_pyproject_sdist_source(clean) == []


def test_build_wheels_sdist_workflow_guardrail() -> None:
    assert guardrails.scan_sdist_workflow(REPO_ROOT) == []

    missing_sdist = (
        "jobs:\n"
        "  publish:\n"
        "    needs: [preflight, build_linux]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            SHA256SUMS.txt\n"
    )
    errs = guardrails.check_sdist_workflow_source(missing_sdist)
    assert any("missing required 'build_sdist' job" in e for e in errs)
    assert any("include 'build_sdist' in 'needs'" in e for e in errs)
    assert any("artifacts/*.tar.gz" in e for e in errs)

    valid_wf = (
        "jobs:\n"
        "  build_sdist:\n"
        "    needs: [preflight]\n"
        "    steps:\n"
        "      - run: maturin sdist --out dist\n"
        "      - uses: actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9\n"
        "        with:\n"
        "          name: sdist\n"
        "          path: dist/*.tar.gz\n"
        "  publish:\n"
        "    needs: [preflight, build_linux, build_sdist]\n"
        "    steps:\n"
        "      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8\n"
        "        with:\n"
        "          subject-path: |\n"
        "            artifacts/*.whl\n"
        "            artifacts/*.tar.gz\n"
        "            SHA256SUMS.txt\n"
    )
    assert guardrails.check_sdist_workflow_source(valid_wf) == []


def test_bare_rayon_dispatch_and_symbol_profiler_guardrails() -> None:
    import profile_rust_symbols as profiler

    assert guardrails.scan_bare_rayon_usage(REPO_ROOT) == []

    bad = guardrails.check_bare_rayon_source(
        "fn run(xs: &mut [f64]) {\n"
        "    xs.par_iter_mut().for_each(|x| *x += 1.0);\n"
        "    let n = rayon::current_num_threads();\n"
        "    let _ = n;\n"
        "}\n",
        "rust/regionmaskx-core/src/demo.rs",
    )
    assert len(bad) == 2

    allowed_test = guardrails.check_bare_rayon_source(
        "#[cfg(test)]\nmod tests {\n    fn ok(xs: &[f64]) { let _ = xs.par_iter(); }\n}\n",
        "rust/regionmaskx-core/src/demo.rs",
    )
    assert allowed_test == []

    allowed_dispatcher = guardrails.check_bare_rayon_source(
        "pub fn w() { let _ = rayon::current_num_threads(); }\n",
        "rust/regionmaskx-core/src/parallel.rs",
    )
    assert allowed_dispatcher == []

    sample_nm = (
        "0000000000100000 00004096 T regionmaskx_core::scanline::run\n"
        "0000000000101000 00001024 t rayon_core::registry::spawn\n"
        "0000000000101400 00000512 t rayon::iter::for_each\n"
    )
    prof = profiler.parse_nm_output(sample_nm, top_n=2)
    assert prof.total_syms == 3
    assert prof.total_bytes == 5632
    assert prof.rayon_syms == 2
    assert prof.rayon_bytes == 1536
    assert prof.top_prefixes[0] == ("regionmaskx_core::scanline", 4096, 1)

    secs = profiler.parse_section_sizes(
        ".text                3742175     96000\n"
        ".eh_frame             272788   5333696\n"
        ".comment                  42         0\n"
    )
    assert secs == {".text": 3742175, ".eh_frame": 272788}


def test_symbol_profiler_require_symbols_fails_on_empty_nm(tmp_path, monkeypatch) -> None:
    import subprocess

    import profile_rust_symbols as profiler

    fake_so = tmp_path / "lib_regionmaskx_rs.so"
    fake_so.write_bytes(b"stripped-placeholder")

    def fake_which(name: str) -> str | None:
        return "/usr/bin/nm" if name == "nm" else None

    def fake_run(cmd: list[str], **_kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="nm: no symbols\n")

    monkeypatch.setattr(profiler.shutil, "which", fake_which)
    monkeypatch.setattr(profiler.subprocess, "run", fake_run)

    rc = profiler.main(["--so", str(fake_so), "--max-rayon-syms", "120", "--require-symbols"])
    assert rc == 1


def test_strip_wheel_extensions_updates_record(tmp_path, monkeypatch) -> None:
    import base64
    import hashlib
    import zipfile

    import profile_rust_symbols as profiler

    whl = tmp_path / "regionmaskx-0.1.1-cp312-cp312-linux_x86_64.whl"
    orig_so = b"UNSTRIPPED_EXTENSION_BYTES"
    stripped_so = b"STRIPPED"
    orig_hash = base64.urlsafe_b64encode(hashlib.sha256(orig_so).digest()).rstrip(b"=").decode("ascii")
    with zipfile.ZipFile(whl, "w") as zf:
        zf.writestr("regionmaskx/_regionmaskx_rs.so", orig_so)
        zf.writestr("regionmaskx/__init__.py", b"__version__ = '0.1.1'\n")
        zf.writestr(
            "regionmaskx-0.1.1.dist-info/RECORD",
            f"regionmaskx/_regionmaskx_rs.so,sha256={orig_hash},{len(orig_so)}\n"
            "regionmaskx/__init__.py,,\n"
            "regionmaskx-0.1.1.dist-info/RECORD,,\n",
        )

    def fake_strip(cmd: list[str], *, check: bool) -> None:
        assert check is True
        assert cmd[1] == "--strip-unneeded"
        from pathlib import Path

        Path(cmd[2]).write_bytes(stripped_so)

    monkeypatch.setattr(profiler.subprocess, "run", fake_strip)
    count = profiler.strip_wheel_extensions(whl, strip_bin="/usr/bin/strip")
    assert count == 1

    exp_hash = base64.urlsafe_b64encode(hashlib.sha256(stripped_so).digest()).rstrip(b"=").decode("ascii")
    with zipfile.ZipFile(whl, "r") as zf:
        assert zf.read("regionmaskx/_regionmaskx_rs.so") == stripped_so
        rec = zf.read("regionmaskx-0.1.1.dist-info/RECORD").decode("utf-8")
        assert f"regionmaskx/_regionmaskx_rs.so,sha256={exp_hash},{len(stripped_so)}" in rec


def _load_optional_dependencies() -> dict[str, list[str]]:
    import re

    raw = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    if sys.version_info >= (3, 11):
        import tomllib

        return dict(tomllib.loads(raw)["project"]["optional-dependencies"])
    try:
        import tomli  # type: ignore[import-not-found]

        return dict(tomli.loads(raw)["project"]["optional-dependencies"])
    except ImportError:
        pass

    extras: dict[str, list[str]] = {}
    in_section = False
    current_key: str | None = None
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            in_section = stripped[1:-1].strip() == "project.optional-dependencies"
            current_key = None
            continue
        if not in_section:
            continue
        if "=" in stripped and "[" in stripped:
            current_key = stripped.split("=", 1)[0].strip()
            extras[current_key] = []
            continue
        if current_key is not None:
            if stripped == "]":
                current_key = None
                continue
            match = re.match(r'^"([^"]+)"', stripped)
            if match:
                extras[current_key].append(match.group(1))
    return extras


def test_python_matrix_and_ci_install_geospatial_extras() -> None:
    import re

    for matrix in (fast_verify.FAST_PYTHON_MATRIX, fast_verify.FULL_PYTHON_MATRIX):
        assert any(row.get("full-optional") == "true" for row in matrix)
        for row in matrix:
            expected = "true" if row["os"] == "ubuntu-24.04" and row["python-version"] == "3.12" else "false"
            assert row.get("full-optional") == expected

    extras = _load_optional_dependencies()
    geo_specs = {spec for group in ("plot", "geopandas", "crs") for spec in extras[group]}
    geo_packages = {re.split(r"[<>=!~;\[\s]", spec, maxsplit=1)[0].strip().lower() for spec in geo_specs}
    assert geo_packages == {"matplotlib", "cartopy", "shapely", "geopandas", "pyproj"}

    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    py_section = ci_text.split("  python-test:\n", 1)[1].split("  macos-verify:\n", 1)[0]
    assert 'if [ "${{ matrix.full-optional }}" = "true" ]; then' in py_section
    assert "if: matrix.full-optional == 'true'" in py_section
    for pkg in sorted(geo_packages):
        assert re.search(rf"\b{re.escape(pkg)}\b", py_section), (
            f"Expected {pkg!r} from pyproject.toml geospatial extras in python-test"
        )
    for spec in sorted(geo_specs):
        if not spec.startswith("matplotlib"):
            assert spec in py_section, f"Expected pinned constraint {spec!r} in python-test"
    for mod in ("cartopy", "geopandas", "pyproj", "shapely"):
        assert f"import {mod}" in py_section or re.search(rf"import\s+[^\n]*\b{re.escape(mod)}\b", py_section)


def test_upstream_checksums_guardrail_and_workflow_refresh_ban() -> None:
    assert guardrails.scan_upstream_checksums(REPO_ROOT) == []

    valid_digest = "a" * 64
    valid_src = (
        "UPSTREAM_SOURCES: dict[str, dict[str, str]] = {\n"
        f'    "ar6_v4": {{"url": "https://example.test/a.zip", "sha256": "{valid_digest}"}},\n'
        "}\n"
        "TIER2_SOURCES = {\n"
        f'    "ne_10": {{"url": "https://example.test/b.zip", "sha256": "{valid_digest}"}},\n'
        "}\n"
    )
    assert guardrails.check_upstream_checksums_source(valid_src) == []

    invalid_src = (
        "UPSTREAM_SOURCES = {\n"
        '    "unpinned_none": {"url": "https://example.test/a.zip", "sha256": None},\n'
        '    "missing_key": {"url": "https://example.test/b.zip"},\n'
        '    "bad_upper": {"url": "https://example.test/c.zip", "sha256": "' + ("A" * 64) + '"},\n'
        '    "bad_short": {"url": "https://example.test/d.zip", "sha256": "deadbeef"},\n'
        "}\n"
        "TIER2_SOURCES = {\n"
        '    "tier2_none": {"url": "https://example.test/e.zip", "sha256": None},\n'
        "}\n"
    )
    errs = guardrails.check_upstream_checksums_source(invalid_src)
    assert len(errs) == 5
    assert any("unpinned_none" in e for e in errs)
    assert any("missing_key" in e and "missing a 'sha256'" in e for e in errs)
    assert any("bad_upper" in e for e in errs)
    assert any("bad_short" in e for e in errs)
    assert any("tier2_none" in e for e in errs)

    missing_catalog_errs = guardrails.check_upstream_checksums_source("UPSTREAM_SOURCES = {}\n")
    assert any("UPSTREAM_SOURCES" in e for e in missing_catalog_errs)
    assert any("TIER2_SOURCES" in e for e in missing_catalog_errs)

    refresh_wf = (
        "jobs:\n"
        "  sync:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 25\n"
        "    steps:\n"
        "      - run: python3 -B tools/update_region_packs.py --refresh-checksums\n"
    )
    wf_errs = guardrails.check_workflow_pinning_source(refresh_wf, ".github/workflows/upstream-sync.yml")
    assert any("--refresh-checksums" in e for e in wf_errs)

    refresh_array_wf = (
        "jobs:\n"
        "  sync:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 25\n"
        "    steps:\n"
        "      - run: |\n"
        "          EXTRA_ARGS+=(--refresh-checksums)\n"
    )
    wf_arr_errs = guardrails.check_workflow_pinning_source(
        refresh_array_wf, ".github/workflows/upstream-sync.yml"
    )
    assert any("--refresh-checksums" in e for e in wf_arr_errs)

    comment_only_wf = (
        "jobs:\n"
        "  sync:\n"
        "    runs-on: ubuntu-24.04\n"
        "    timeout-minutes: 25\n"
        "    steps:\n"
        "      # Never pass --refresh-checksums in CI\n"
        "      - run: python3 -B tools/update_region_packs.py --dry-run\n"
    )
    assert (
        guardrails.check_workflow_pinning_source(comment_only_wf, ".github/workflows/upstream-sync.yml") == []
    )


def test_download_direct_fail_closed_and_refresh_mode(
    tmp_path: pathlib.Path,
    monkeypatch,
    capsys,
) -> None:
    import hashlib
    import io
    import urllib.request

    import pytest
    import update_region_packs as updater

    payload = b"natural-earth-boundary-bytes"
    valid_sha = hashlib.sha256(payload).hexdigest()
    wrong_sha = "0" * 64

    class _FakeResp(io.BytesIO):
        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    class _FakeOpener:
        def __init__(self, body: bytes) -> None:
            self.body = body
            self.calls = 0

        def open(self, req: object, timeout: int = 120) -> _FakeResp:
            self.calls += 1
            return _FakeResp(self.body)

    opener = _FakeOpener(payload)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *a, **kw: opener)

    dst = tmp_path / "archive.zip"

    # Missing or malformed digests must fail closed before network or disk writes.
    for bad_digest in (None, "", "not-hex", "A" * 64, "a" * 63):
        with pytest.raises(ValueError, match="SHA-256"):
            updater.download_direct("https://example.test/a.zip", dst, bad_digest)
        assert not dst.exists()
    assert opener.calls == 0

    # Fresh download with mismatched digest must raise RuntimeError without writing dst.
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        updater.download_direct("https://example.test/a.zip", dst, wrong_sha)
    assert not dst.exists()
    assert opener.calls == 1

    # Fresh download with matching digest writes dst atomically.
    out = updater.download_direct("https://example.test/a.zip", dst, valid_sha)
    assert out == dst
    assert dst.read_bytes() == payload
    assert opener.calls == 2

    # Cached file with matching digest returns without network call.
    out_cached = updater.download_direct("https://example.test/a.zip", dst, valid_sha)
    assert out_cached == dst
    assert opener.calls == 2

    # Cached file with mismatched digest fails closed without overwriting dst.
    with pytest.raises(RuntimeError, match="SHA256 mismatch for cached"):
        updater.download_direct("https://example.test/a.zip", dst, wrong_sha)
    assert dst.read_bytes() == payload
    assert opener.calls == 2

    # Explicit refresh_checksums=True downloads fresh bytes, prints digest, and writes dst.
    new_payload = b"updated-upstream-bytes"
    new_sha = hashlib.sha256(new_payload).hexdigest()
    opener.body = new_payload
    refreshed = updater.download_direct(
        "https://example.test/a.zip",
        dst,
        None,
        refresh_checksums=True,
    )
    assert refreshed == dst
    assert dst.read_bytes() == new_payload
    assert opener.calls == 3
    captured = capsys.readouterr().out
    assert new_sha in captured
    assert "[refresh-checksums]" in captured
