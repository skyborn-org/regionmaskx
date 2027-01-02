#!/usr/bin/env python3
"""Lightweight architectural, lazy-import, privacy, PR-diff, and CPD guardrails for regionmaskx."""

from __future__ import annotations

import argparse
import ast
from bisect import bisect_right
import concurrent.futures
from dataclasses import dataclass
import fnmatch
import os
import pathlib
import re
import subprocess
import sys
import time
import zlib

sys.dont_write_bytecode = True

LOCAL_PATH_PREFIXES = ("/" + "Users/", "/" + "Volumes/")
PRIVACY_PATTERNS: tuple[str, ...] = (
    "/" + "Users/",
    "/" + "Volumes/",
    "gdou" + "_sugon",
    "gdou" + "_GPU",
    "gdou" + "_liuclei",
    "qy" + "su",
    "liuchun" + "lei",
    "/data" + "4/",
    "/data" + "5/",
)
PRIVACY_REGEXES: tuple[re.Pattern[str], ...] = (re.compile(r"\b" + "comp" + r"ute\d+\b"),)
BINARY_MEDIA_SUFFIXES = frozenset(
    {".zst", ".mp4", ".gif", ".png", ".jpg", ".jpeg", ".webp", ".ico", ".woff2"}
)

FORBIDDEN_HEAVY_TOP_IMPORTS = frozenset(
    {"xarray", "cf_xarray", "dask", "pandas", "geopandas", "shapely", "matplotlib", "cartopy"}
)
NO_NUMPY_TOP_MODULES = frozenset(
    {
        "src/regionmaskx/__init__.py",
        "src/regionmaskx/defined.py",
        "src/regionmaskx/options.py",
        "src/regionmaskx/xarray.py",
    }
)

DEAD_CODE_RE = re.compile(r"allow\([^)]*dead_code")
ALLOW_SAFETY_CLIPPY_RE = re.compile(
    r"allow\([^)]*clippy::(?:"
    r"panic|panic_in_result_fn|unwrap_used|expect_used|undocumented_unsafe_blocks|"
    r"arithmetic_side_effects|indexing_slicing|cast_possible_truncation|"
    r"cast_sign_loss|cast_possible_wrap"
    r")\b"
)
BARE_ALLOW_ATTR_RE = re.compile(r"#!?\[allow\(")
BARE_RAYON_DISPATCH_RE = re.compile(
    r"(?:"
    r"\.(?:into_par_iter|par_iter|par_iter_mut|par_chunks|par_chunks_mut|"
    r"par_chunks_exact|par_chunks_exact_mut|par_sort|par_sort_unstable|"
    r"par_sort_by|par_sort_unstable_by|par_windows|par_bridge)\s*\("
    r"|\brayon::"
    r")"
)
PARALLEL_DISPATCH_ALLOWLIST = frozenset({"rust/regionmaskx-core/src/parallel.rs"})
CFG_TEST_ATTR_RE = re.compile(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
RUST_MILESTONE_TEST_RE = re.compile(r"\bfn\s+test_(?:phase|audit)")
PY_MILESTONE_TEST_RE = re.compile(r"\bdef\s+test_(?:phase|audit)")
INTERNAL_LIB_NAME_RE = re.compile(r"(?:^|_)(?:numpy|np|xarray|xr|dask)(?:_|$)", re.IGNORECASE)
APPROVED_INTERNAL_LIB_SHIMS = frozenset(
    {
        "_coerce_weights_np",
        "_try_import_xarray",
        "_require_xarray",
        "_resolve_2d_coords_for_xarray",
        "_wrap_2d_mask_xarray",
        "_wrap_3d_mask_xarray",
        "_order_xarray_for_grid",
        "_clip_ring_x_slab_numpy",
        "_order_xarray_for_plan",
        "_want_xarray",
        "_try_import_xarray_lazy",
        "_prepare_dask_layout",
        "_compile_dask_plan",
        "_prepare_eager_dask_plan",
    }
)
OVERSIZED_FILE_LINE_THRESHOLD = 3000
TEST_ISSUE_SUFFIX_RE = re.compile(r"^test_.*_[0-9]+\.py$")
ROADMAP_STAGE_FILENAME_RE = re.compile(
    r"(?:^|[_-])(?:stage|phase)[_-]?\d+[a-z]?(?:[_.-]|$)",
    re.IGNORECASE,
)

CPD_SKIP_DIRS = {"tests", "target", "tools", "extern", "archive"}
PYTHON_TOKEN_RE = re.compile(
    r"#[^\n]*"
    r"|(?:[rRbBfFuU]{0,2}(?:\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'))"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?"
    r"|[+\-*/%&|^~<>!=]=?|//=?|\*\*=?|<<=?|>>=?|:=|->|[()\[\]{},.:;@]"
)
RUST_TOKEN_RE = re.compile(
    r"//[^\n]*"
    r"|/\*[\s\S]*?\*/"
    r"|r#*\"[\s\S]*?\"#*"
    r"|b?\"(?:\\.|[^\"\\])*\""
    r"|'(?:\\.|[^'\\\s]|[^\s']+(?='))'"
    r"|[A-Za-z_][A-Za-z0-9_]*"
    r"|[0-9][0-9_]*(?:\.[0-9_]+)?(?:[eE][+-]?[0-9_]+)?(?:[iu](?:8|16|32|64|128|size)|f(?:32|64))?"
    r"|::|->|=>|\.\.=|\.\.|&&|\|\||<<=?|>>=?|[+\-*/%&|^!<>]=?|[()\[\]{},.;:?@#~$]"
)
ROLLING_BASE = 1_000_000_007
ROLLING_MASK = (1 << 64) - 1


def _iter_tracked_files(root: pathlib.Path, roots: tuple[str, ...]) -> list[pathlib.Path]:
    """Return tracked and non-ignored workspace files under roots via git ls-files."""
    if (root / ".git").exists():
        try:
            out = subprocess.check_output(
                ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *roots],
                cwd=root,
                stderr=subprocess.DEVNULL,
            )
            paths = [root / item.decode("utf-8", errors="ignore") for item in out.split(b"\x00") if item]
            return sorted(p for p in paths if p.is_file())
        except (OSError, subprocess.CalledProcessError):
            pass
    found: list[pathlib.Path] = []
    for sub in roots:
        base = root / sub
        if base.exists():
            found.extend(p for p in base.rglob("*") if p.is_file())
    return sorted(found)


def scan_bytecode_and_cache(root: pathlib.Path) -> list[str]:
    """Fail if any __pycache__, .pytest_cache, or .pyc files exist under the workspace."""
    errors: list[str] = []
    for p in root.rglob("*"):
        if ".git" in p.parts or "target" in p.parts:
            continue
        if p.name in {"__pycache__", ".pytest_cache"} or p.suffix == ".pyc":
            errors.append(f"bytecode/cache artifact found: {p.relative_to(root).as_posix()}")
    return sorted(errors)


def scan_privacy_and_local_paths(root: pathlib.Path) -> list[str]:
    """Fail if tracked source, test, tool, workflow, or doc files leak local/private strings."""
    errors: list[str] = []
    candidates = list(_iter_tracked_files(root, ("rust", "src", "tests", "tools", ".github", "docs")))
    for fname in ("Cargo.toml", "pyproject.toml", "clippy.toml", "deny.toml", ".readthedocs.yaml"):
        p = root / fname
        if p.is_file():
            candidates.append(p)
    candidates.extend(sorted(p for p in root.glob("*.md") if p.is_file()))
    seen: set[pathlib.Path] = set()
    for path in candidates:
        if path in seen or path.suffix.lower() in BINARY_MEDIA_SUFFIXES:
            continue
        seen.add(path)
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root).as_posix()
        for lineno, line in enumerate(text.splitlines(), 1):
            for pat in PRIVACY_PATTERNS:
                if pat in line:
                    if path.name in {"with_ramdisk.sh", "update_region_packs.py"} and pat == "/" + "Volumes/":
                        continue
                    errors.append(f"privacy/local path leak: {rel}:{lineno}: [{pat}] {line.strip()}")
            for regex in PRIVACY_REGEXES:
                if regex.search(line):
                    errors.append(
                        f"privacy/local path leak: {rel}:{lineno}: [{regex.pattern}] {line.strip()}"
                    )
    return errors


def check_lazy_imports_source(
    source: str,
    label: str,
    *,
    filename: str | None = None,
) -> list[str]:
    """Check one Python module source string for forbidden top-level heavy imports."""
    rel_key = (filename or label).replace("\\", "/")
    forbidden: set[str] = set(FORBIDDEN_HEAVY_TOP_IMPORTS)
    if rel_key in NO_NUMPY_TOP_MODULES:
        forbidden.add("numpy")

    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                top = alias.name.split(".", 1)[0]
                if top in forbidden:
                    errors.append(
                        f"lazy-import violation: {label}:{stmt.lineno}: "
                        f"top-level 'import {alias.name}' must be lazy"
                    )
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            top = stmt.module.split(".", 1)[0]
            if top in forbidden:
                errors.append(
                    f"lazy-import violation: {label}:{stmt.lineno}: "
                    f"top-level 'from {stmt.module} import ...' must be lazy"
                )
    return errors


def scan_lazy_imports(root: pathlib.Path) -> list[str]:
    """Enforce lazy optional/heavy imports across src/regionmaskx/**/*.py."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("src/regionmaskx",)):
        if path.suffix != ".py":
            continue
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        errors.extend(check_lazy_imports_source(source, rel, filename=rel))
    return errors


def check_internal_lib_helper_names_source(source: str, label: str) -> list[str]:
    """Flag private helpers carrying third-party library names outside allowlisted shims."""
    errors: list[str] = []
    tree = ast.parse(source, filename=label)
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        name = node.name
        if not name.startswith("_") or (name.startswith("__") and name.endswith("__")):
            continue
        if name in APPROVED_INTERNAL_LIB_SHIMS:
            continue
        if INTERNAL_LIB_NAME_RE.search(name):
            errors.append(
                f"internal lib-named helper: {label}:{node.lineno}: def {name} "
                "(use neutral semantic/container naming instead of library names)"
            )
    return errors


def scan_internal_lib_helper_names(root: pathlib.Path) -> list[str]:
    """Enforce library-neutral internal helper naming across src/regionmaskx/."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("src/regionmaskx",)):
        if path.suffix != ".py":
            continue
        source = path.read_text(encoding="utf-8")
        rel = path.relative_to(root).as_posix()
        errors.extend(check_internal_lib_helper_names_source(source, rel))
    return errors


def check_test_filename_issue_suffix(name: str) -> str | None:
    """Flag test module names carrying an issue-number suffix such as test_*_99.py."""
    if TEST_ISSUE_SUFFIX_RE.match(name):
        return f"test filename must not end with an issue-number suffix: {name}"
    return None


def check_roadmap_stage_filename(name: str) -> str | None:
    """Flag source, test, fixture, or tool filenames encoding roadmap stage/phase labels."""
    if ROADMAP_STAGE_FILENAME_RE.search(name):
        return f"filename must use semantic domain naming instead of a roadmap stage/phase label: {name}"
    return None


def scan_test_filename_issue_suffixes(root: pathlib.Path) -> list[str]:
    """Ensure tests/test_*.py filenames do not regress to _<issue>.py suffixes."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("tests",)):
        msg = check_test_filename_issue_suffix(path.name)
        if msg is not None:
            errors.append(f"{msg} ({path.relative_to(root).as_posix()})")
    return errors


def scan_roadmap_stage_filenames(root: pathlib.Path) -> list[str]:
    """Ensure tracked files under rust/, src/, tests/, and tools/ avoid stage/phase labels."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust", "src", "tests", "tools")):
        msg = check_roadmap_stage_filename(path.name)
        if msg is not None:
            errors.append(f"{msg} ({path.relative_to(root).as_posix()})")
    return errors


def check_rust_allow_attributes_source(source: str, label: str) -> list[str]:
    """Reject bare #[allow(...)] attributes in Rust source files."""
    errors: list[str] = []
    for lineno, raw_line in enumerate(source.splitlines(), 1):
        code_part = raw_line.split("//", 1)[0]
        if BARE_ALLOW_ATTR_RE.search(code_part):
            errors.append(
                f"bare #[allow(...)] attribute forbidden in Rust "
                f'(use #[expect(..., reason = "...")] or fix the site): '
                f"{label}:{lineno}: {raw_line.strip()}"
            )
    return errors


def check_bare_rayon_source(source: str, label: str) -> list[str]:
    """Reject bare Rayon iterator/API calls outside the centralized parallel dispatcher."""
    norm_label = label.replace("\\", "/")
    if norm_label in PARALLEL_DISPATCH_ALLOWLIST:
        return []
    errors: list[str] = []
    pending_test = False
    in_test_block = False
    test_depth = 0
    for lineno, raw_line in enumerate(source.splitlines(), 1):
        code = raw_line.split("//", 1)[0]
        if in_test_block:
            test_depth += code.count("{") - code.count("}")
            if test_depth <= 0:
                in_test_block = False
                test_depth = 0
            continue
        if CFG_TEST_ATTR_RE.search(code):
            pending_test = True
            opens = code.count("{")
            closes = code.count("}")
            if opens > closes:
                in_test_block = True
                test_depth = opens - closes
                pending_test = False
            continue
        if pending_test:
            opens = code.count("{")
            closes = code.count("}")
            if opens > 0:
                in_test_block = opens > closes
                test_depth = max(0, opens - closes)
                pending_test = False
                continue
            if code.strip().endswith(";"):
                pending_test = False
                continue
        if BARE_RAYON_DISPATCH_RE.search(code):
            errors.append(
                f"bare Rayon call forbidden outside centralized dispatcher "
                f"(use regionmaskx_core::parallel::*): {norm_label}:{lineno}: {raw_line.strip()}"
            )
    return errors


def scan_bare_rayon_usage(root: pathlib.Path) -> list[str]:
    """Enforce centralized Rayon dispatch across non-test rust/**/*.rs files."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust",)):
        if path.suffix != ".rs" or "/tests/" in path.as_posix():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root).as_posix()
        errors.extend(check_bare_rayon_source(text, rel))
    return errors


def scan_rust_allow_attributes(root: pathlib.Path) -> list[str]:
    """Enforce #[expect(..., reason = "...")] instead of bare #[allow(...)] across rust/**/*.rs."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, ("rust",)):
        if path.suffix != ".rs":
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(root).as_posix()
        errors.extend(check_rust_allow_attributes_source(text, rel))
    return errors


def check_diff_added_line(path_str: str, lineno: str, line: str) -> str | None:
    """Validate one newly added PR-diff line against dead_code, bare allow, privacy, and milestone rules."""
    if not path_str.endswith("with_ramdisk.sh") and not path_str.endswith("update_region_packs.py"):
        for prefix in LOCAL_PATH_PREFIXES:
            if prefix in line:
                return f"local path leak in PR diff: {path_str}:{lineno}: {line.strip()}"
    if path_str.startswith("rust/") and path_str.endswith(".rs"):
        code_part = line.split("//", 1)[0]
        if DEAD_CODE_RE.search(code_part):
            return f"new #[allow(dead_code)] in PR diff: {path_str}:{lineno}: {line.strip()}"
        if ALLOW_SAFETY_CLIPPY_RE.search(code_part):
            return (
                f"new bare #[allow(clippy::...)] safety suppression in PR diff "
                f'(fix the site or use #[expect(clippy::..., reason = "...")]): '
                f"{path_str}:{lineno}: {line.strip()}"
            )
        if BARE_ALLOW_ATTR_RE.search(code_part):
            return (
                f"new bare #[allow(...)] attribute in PR diff "
                f'(fix the site or use #[expect(..., reason = "...")]): '
                f"{path_str}:{lineno}: {line.strip()}"
            )
        if RUST_MILESTONE_TEST_RE.search(line):
            return f"milestone test name in PR diff: {path_str}:{lineno}: {line.strip()}"
    elif path_str.startswith("tests/") and path_str.endswith(".py"):
        if PY_MILESTONE_TEST_RE.search(line):
            return f"milestone test name in PR diff: {path_str}:{lineno}: {line.strip()}"
    return None


def scan_pr_diff(root: pathlib.Path, base_ref: str) -> list[str]:
    """Scan added lines in git diff <base_ref>...HEAD for regressions."""
    diff = subprocess.check_output(
        ["git", "diff", "--unified=0", "--no-color", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    errors: list[str] = []
    current_file: str | None = None
    line_num = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:]
            continue
        if raw.startswith("+++ "):
            current_file = None
            continue
        m = hunk_re.match(raw)
        if m:
            line_num = int(m.group(1))
            continue
        if raw.startswith("+") and current_file is not None:
            added = raw[1:]
            err = check_diff_added_line(current_file, str(line_num), added)
            if err:
                errors.append(err)
            line_num += 1
    return errors


def check_oversized_file_growth(
    rel_path: str,
    base_lines: int,
    current_lines: int,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> str | None:
    """Return a non-blocking advisory when a PR grows a file past the LOC threshold."""
    if current_lines > threshold and current_lines > base_lines:
        return (
            f"oversized file grew beyond {threshold} lines: "
            f"{rel_path} ({base_lines} -> {current_lines} lines)"
        )
    return None


def collect_oversized_file_advisories(
    root: pathlib.Path,
    base_ref: str,
    threshold: int = OVERSIZED_FILE_LINE_THRESHOLD,
) -> list[str]:
    """Check modified Python/Rust implementation files in PR diff for >threshold growth."""
    diff = subprocess.run(
        ["git", "diff", "--name-only", f"{base_ref}...HEAD"],
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    if diff.returncode != 0:
        return []
    advisories: list[str] = []
    for raw in diff.stdout.splitlines():
        rel = raw.strip()
        if not rel:
            continue
        if not (
            (rel.startswith("src/") and rel.endswith(".py"))
            or (rel.startswith("rust/") and rel.endswith(".rs"))
        ):
            continue
        cur_path = root / rel
        if not cur_path.is_file():
            continue
        current_lines = len(cur_path.read_text(encoding="utf-8", errors="ignore").splitlines())
        base_proc = subprocess.run(
            ["git", "show", f"{base_ref}:{rel}"],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
        base_lines = len(base_proc.stdout.splitlines()) if base_proc.returncode == 0 else 0
        adv = check_oversized_file_growth(rel, base_lines, current_lines, threshold=threshold)
        if adv is not None:
            advisories.append(adv)
    return advisories


@dataclass(frozen=True)
class TokenizedFile:
    """Token stream and rolling-window digests for one source file."""

    rel_path: str
    lang: str
    line_count: int
    tokens: tuple[str, ...]
    lines: tuple[int, ...]
    window_hashes: tuple[int, ...]


@dataclass(frozen=True)
class CloneMatch:
    """One verified duplicated block pair exceeding line and token thresholds."""

    lang: str
    file_a: str
    start_a: int
    end_a: int
    file_b: str
    start_b: int
    end_b: int
    tok_start_b: int
    token_count: int


@dataclass(frozen=True)
class LangCpdSummary:
    """Per-language copy-paste duplication summary metrics."""

    label: str
    files: int
    lines: int
    tokens: int
    clones: int
    dup_lines: int
    dup_tokens: int

    @property
    def lines_pct(self) -> float:
        return 100.0 * self.dup_lines / max(self.lines, 1)

    @property
    def tokens_pct(self) -> float:
        return 100.0 * self.dup_tokens / max(self.tokens, 1)


def _collect_cpd_targets(root: pathlib.Path) -> list[tuple[pathlib.Path, str, str]]:
    """Collect tracked non-test Rust and Python implementation files for CPD."""
    targets: list[tuple[pathlib.Path, str, str]] = []
    for path in _iter_tracked_files(root, ("src", "rust")):
        rel = path.relative_to(root)
        if set(rel.parts) & CPD_SKIP_DIRS:
            continue
        if rel.parts[0] == "src" and path.suffix == ".py":
            targets.append((path, rel.as_posix(), "python"))
        elif rel.parts[0] == "rust" and path.suffix == ".rs" and path.name != "tests.rs":
            targets.append((path, rel.as_posix(), "rust"))
    return targets


def _tokenize_and_hash_worker(task: tuple[str, str, str, int]) -> TokenizedFile:
    """Worker entrypoint: lex one source file and compute rolling W-token hashes."""
    abs_path, rel_path, lang, min_tokens = task
    text = pathlib.Path(abs_path).read_text(encoding="utf-8", errors="ignore")
    line_count = len(text.splitlines())
    pattern = PYTHON_TOKEN_RE if lang == "python" else RUST_TOKEN_RE

    newlines = [idx for idx, ch in enumerate(text) if ch == "\n"]
    toks: list[str] = []
    tok_lines: list[int] = []
    digests: list[int] = []
    for match in pattern.finditer(text):
        lexeme = match.group(0)
        toks.append(lexeme)
        tok_lines.append(bisect_right(newlines, match.start()) + 1)
        raw = lexeme.encode("utf-8")
        digests.append(((zlib.crc32(raw) & 0xFFFFFFFF) << 32) | (zlib.adler32(raw) & 0xFFFFFFFF))

    window_hashes: list[int] = []
    if len(digests) >= min_tokens:
        pow_base = pow(ROLLING_BASE, min_tokens - 1, 1 << 64)
        rolling = 0
        for d in digests[:min_tokens]:
            rolling = (rolling * ROLLING_BASE + d) & ROLLING_MASK
        window_hashes.append(rolling)
        for idx in range(min_tokens, len(digests)):
            rolling = (
                (rolling - digests[idx - min_tokens] * pow_base) * ROLLING_BASE + digests[idx]
            ) & ROLLING_MASK
            window_hashes.append(rolling)

    return TokenizedFile(
        rel_path=rel_path,
        lang=lang,
        line_count=line_count,
        tokens=tuple(toks),
        lines=tuple(tok_lines),
        window_hashes=tuple(window_hashes),
    )


def _tokenize_parallel(
    tasks: list[tuple[str, str, str, int]],
    workers: int,
    t0: float,
) -> list[TokenizedFile]:
    """Run file tokenization across worker processes with sequential fallback."""
    if workers <= 1 or len(tasks) < 4:
        return [_tokenize_and_hash_worker(t) for t in tasks]
    try:
        results: list[TokenizedFile | None] = [None] * len(tasks)
        step = max(1, len(tasks) // 4)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            future_to_idx = {
                pool.submit(_tokenize_and_hash_worker, task): idx for idx, task in enumerate(tasks)
            }
            done_count = 0
            for fut in concurrent.futures.as_completed(future_to_idx):
                idx = future_to_idx[fut]
                results[idx] = fut.result()
                done_count += 1
                if done_count % step == 0 or done_count == len(tasks):
                    print(
                        f"[cpd]   tokenized {done_count}/{len(tasks)} files ({time.perf_counter() - t0:.2f}s)",
                        flush=True,
                    )
        return [item for item in results if item is not None]
    except (OSError, PermissionError):
        return [_tokenize_and_hash_worker(t) for t in tasks]


def _find_language_clones(
    files: list[TokenizedFile],
    min_lines: int,
    min_tokens: int,
) -> list[CloneMatch]:
    """Find maximal verified clones among files of the same language."""
    index: dict[int, list[tuple[int, int]]] = {}
    for file_idx, tf in enumerate(files):
        for pos, hval in enumerate(tf.window_hashes):
            index.setdefault(hval, []).append((file_idx, pos))

    seen_spans: set[tuple[int, int, int, int, int]] = set()
    matches: list[CloneMatch] = []
    for postings in index.values():
        if len(postings) < 2 or len(postings) > 64:
            continue
        for i, (fa_idx, pa) in enumerate(postings):
            for fb_idx, pb in postings[i + 1 :]:
                if fa_idx == fb_idx and abs(pb - pa) < min_tokens:
                    continue
                if fa_idx > fb_idx or (fa_idx == fb_idx and pa > pb):
                    fa_i, pa_i, fb_i, pb_i = fb_idx, pb, fa_idx, pa
                else:
                    fa_i, pa_i, fb_i, pb_i = fa_idx, pa, fb_idx, pb
                t_a = files[fa_i]
                t_b = files[fb_i]
                if pa_i > 0 and pb_i > 0 and t_a.tokens[pa_i - 1] == t_b.tokens[pb_i - 1]:
                    continue
                if t_a.tokens[pa_i : pa_i + min_tokens] != t_b.tokens[pb_i : pb_i + min_tokens]:
                    continue
                length = min_tokens
                max_len = min(len(t_a.tokens) - pa_i, len(t_b.tokens) - pb_i)
                if fa_i == fb_i:
                    max_len = min(max_len, pb_i - pa_i)
                while length < max_len and t_a.tokens[pa_i + length] == t_b.tokens[pb_i + length]:
                    length += 1
                span_key = (fa_i, pa_i, fb_i, pb_i, length)
                if span_key in seen_spans:
                    continue
                sa, ea = t_a.lines[pa_i], t_a.lines[pa_i + length - 1]
                sb, eb = t_b.lines[pb_i], t_b.lines[pb_i + length - 1]
                if (ea - sa + 1) < min_lines or (eb - sb + 1) < min_lines:
                    continue
                seen_spans.add(span_key)
                matches.append(
                    CloneMatch(
                        lang=t_a.lang,
                        file_a=t_a.rel_path,
                        start_a=sa,
                        end_a=ea,
                        file_b=t_b.rel_path,
                        start_b=sb,
                        end_b=eb,
                        tok_start_b=pb_i,
                        token_count=length,
                    )
                )
    return matches


def _count_duplication_coverage(
    matches: list[CloneMatch],
) -> tuple[dict[str, set[int]], dict[str, set[int]]]:
    """Count duplicated lines and tokens by marking each N-1 duplicate span."""
    covered_lines: dict[str, set[int]] = {}
    covered_tokens: dict[str, set[int]] = {}
    for m in matches:
        covered_lines.setdefault(m.file_b, set()).update(range(m.start_b, m.end_b + 1))
        covered_tokens.setdefault(m.file_b, set()).update(range(m.tok_start_b, m.tok_start_b + m.token_count))
    return covered_lines, covered_tokens


def _format_cpd_console_table(
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
) -> list[str]:
    """Render a 7-column Unicode summary table."""
    headers = (
        "Format",
        "Files analyzed",
        "Total lines",
        "Total tokens",
        "Clones found",
        "Duplicated lines",
        "Duplicated tokens",
    )
    table_rows = [
        (
            r.label,
            str(r.files),
            str(r.lines),
            str(r.tokens),
            str(r.clones),
            f"{r.dup_lines} ({r.lines_pct:.2f}%)",
            f"{r.dup_tokens} ({r.tokens_pct:.2f}%)",
        )
        for r in (*rows, total)
    ]
    widths = [max(len(headers[c]), *(len(row[c]) for row in table_rows)) for c in range(7)]

    def _rule(left: str, mid: str, right: str) -> str:
        return left + mid.join("─" * (w + 2) for w in widths) + right

    def _fmt(row: tuple[str, ...]) -> str:
        return "│" + "│".join(f" {row[c].ljust(widths[c])} " for c in range(7)) + "│"

    sep = _rule("├", "┼", "┤")
    out = [_rule("┌", "┬", "┐"), _fmt(headers)]
    for r in table_rows:
        out.append(sep)
        out.append(_fmt(r))
    out.append(_rule("└", "┴", "┘"))
    return out


def _write_cpd_markdown_summary(
    summary_path: str,
    rows: list[LangCpdSummary],
    total: LangCpdSummary,
    top_matches: list[CloneMatch],
    *,
    total_clones: int,
    threshold: float,
    elapsed: float,
) -> None:
    """Append a Markdown summary table and structured duplicate report to GITHUB_STEP_SUMMARY."""
    status = "PASS" if total.lines_pct <= threshold else "FAIL"
    lines = [
        f"### Copy-Paste Duplication Guard ({status}: {total.lines_pct:.2f}% <= {threshold:.2f}% in {elapsed:.3f}s)",
        "",
        "| Format | Files analyzed | Total lines | Total tokens | Clones found | Duplicated lines | Duplicated tokens |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in (*rows, total):
        name = f"**{r.label}**" if r is total else r.label
        lines.append(
            f"| {name} | {r.files} | {r.lines} | {r.tokens} | {r.clones} "
            f"| {r.dup_lines} ({r.lines_pct:.2f}%) | {r.dup_tokens} ({r.tokens_pct:.2f}%) |"
        )
    if top_matches:
        lines.extend(
            [
                "",
                f"<details><summary>Duplicate clone report (top {len(top_matches)} of {total_clones})</summary>",
                "",
                "| # | Format | Lines | Tokens | Location A | Location B |",
                "| ---: | --- | ---: | ---: | --- | --- |",
            ]
        )
        for idx, m in enumerate(top_matches, 1):
            span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
            lines.append(
                f"| {idx} | {m.lang} | {span_lines} | {m.token_count} "
                f"| `{m.file_a}:{m.start_a}-{m.end_a}` | `{m.file_b}:{m.start_b}-{m.end_b}` |"
            )
        lines.extend(["", "</details>", ""])
    with pathlib.Path(summary_path).open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def run_cpd(
    root: pathlib.Path,
    *,
    min_lines: int = 30,
    min_tokens: int = 120,
    threshold: float = 2.0,
    workers: int | None = None,
    summary_path: str | None = None,
) -> tuple[bool, list[str]]:
    """Run multiprocess rolling-hash copy-paste detection across src/ and rust/."""
    t0 = time.perf_counter()
    targets = _collect_cpd_targets(root)
    py_count = sum(1 for _, _, lang in targets if lang == "python")
    rs_count = sum(1 for _, _, lang in targets if lang == "rust")
    n_workers = workers if workers and workers > 0 else min(os.cpu_count() or 2, 8)
    print(
        f"[cpd] Stage 1/3: tokenizing {len(targets)} files "
        f"({py_count} python, {rs_count} rust) with {n_workers} worker(s)...",
        flush=True,
    )

    tasks = [(str(path), rel, lang, min_tokens) for path, rel, lang in targets]
    tokenized = _tokenize_parallel(tasks, n_workers, t0)

    print(
        f"[cpd] Stage 2/3: matching {min_tokens}-token windows (min {min_lines} lines)...",
        flush=True,
    )
    by_lang: dict[str, list[TokenizedFile]] = {"python": [], "rust": []}
    for tf in tokenized:
        by_lang.setdefault(tf.lang, []).append(tf)

    all_matches: list[CloneMatch] = []
    rows: list[LangCpdSummary] = []
    for lang in ("python", "rust"):
        group = by_lang.get(lang, [])
        matches = _find_language_clones(group, min_lines=min_lines, min_tokens=min_tokens)
        cov_lines, cov_tokens = _count_duplication_coverage(matches)
        rows.append(
            LangCpdSummary(
                label=lang,
                files=len(group),
                lines=sum(tf.line_count for tf in group),
                tokens=sum(len(tf.tokens) for tf in group),
                clones=len(matches),
                dup_lines=sum(len(s) for s in cov_lines.values()),
                dup_tokens=sum(len(s) for s in cov_tokens.values()),
            )
        )
        all_matches.extend(matches)

    total = LangCpdSummary(
        label="Total:",
        files=sum(r.files for r in rows),
        lines=sum(r.lines for r in rows),
        tokens=sum(r.tokens for r in rows),
        clones=sum(r.clones for r in rows),
        dup_lines=sum(r.dup_lines for r in rows),
        dup_tokens=sum(r.dup_tokens for r in rows),
    )
    elapsed = time.perf_counter() - t0
    sorted_matches = sorted(all_matches, key=lambda m: (-m.token_count, m.file_a, m.start_a))
    console_clones = sorted_matches[:20]
    summary_clones = sorted_matches[:25]

    print(
        f"[cpd] Stage 3/3: clone report (showing top {len(console_clones)} of {total.clones}):",
        flush=True,
    )
    for m in console_clones:
        span_lines = max(m.end_a - m.start_a + 1, m.end_b - m.start_b + 1)
        print(f"Clone found ({m.lang}):", flush=True)
        print(
            f" - {m.file_a} [{m.start_a} - {m.end_a}] ({span_lines} lines, {m.token_count} tokens)",
            flush=True,
        )
        print(f"   {m.file_b} [{m.start_b} - {m.end_b}]", flush=True)
    if total.clones > len(console_clones):
        print(
            f"... ({total.clones - len(console_clones)} additional smaller clones omitted)",
            flush=True,
        )

    for table_line in _format_cpd_console_table(rows, total):
        print(table_line, flush=True)
    print(f"Found {total.clones} clones.", flush=True)
    print(
        f"Detection time:: {elapsed:.3f}s (threshold <= {threshold:.2f}%)",
        flush=True,
    )

    if summary_path:
        _write_cpd_markdown_summary(
            summary_path,
            rows,
            total,
            summary_clones,
            total_clones=total.clones,
            threshold=threshold,
            elapsed=elapsed,
        )

    if total.lines_pct > threshold:
        return False, [
            f"CPD duplication {total.lines_pct:.2f}% exceeds threshold {threshold:.2f}% "
            f"({total.dup_lines}/{total.lines} lines across {total.clones} clones)"
        ]
    return True, []


WORKFLOW_USES_RE = re.compile(r"^\s*(?:-\s*)?uses:\s*([^\s#]+)")
FULL_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
IMAGE_DIGEST_RE = re.compile(r"@sha256:[0-9a-f]{64}\b")
LATEST_TAG_RE = re.compile(r"(?<!:):latest(?![A-Za-z0-9_.-])")
UNVERIFIED_PIPE_SH_RE = re.compile(
    r"\b(?:curl|wget)\b[^|\n]*\|\s*(?:env\s+)?(?:ba)?sh\b|https?://sh\.rustup\.rs\b"
)
GH_RELEASE_DOWNLOAD_RE = re.compile(r"\bgh\s+release\s+download\b(?P<args>.*)")
UBUNTU_LATEST_RE = re.compile(r"\bubuntu-latest\b")
DOCKER_PULL_RE = re.compile(r"\bdocker\s+pull\b")
DOCKER_PULL_GUARDED_RE = re.compile(r"\b(?:if|until)\b.*\bdocker\s+pull\b|\bdocker\s+pull\b.*(?:&&|\|\|)")
SHELL_LOOP_START_RE = re.compile(r"^\s*(?:for|while|until)\b")
SHELL_LOOP_DONE_RE = re.compile(r"^\s*done\b")
SHELL_SLEEP_RE = re.compile(r"\bsleep\b")
PR_LABEL_GUARD_RE = re.compile(r"\bgithub\.event\.pull_request\.labels\b")
YAML_KEY_RE = re.compile(r"^(?P<indent> *)(?P<key>[A-Za-z0-9_-]+):(?P<rest>.*)$")
LABELED_WORD_RE = re.compile(r"\blabeled\b")
REFRESH_CHECKSUMS_FLAG_RE = re.compile(r"(?<![A-Za-z0-9_-])--refresh-checksums(?![A-Za-z0-9_-])")
SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
UPSTREAM_SOURCE_CATALOGS: tuple[str, ...] = ("UPSTREAM_SOURCES", "TIER2_SOURCES")


def _is_retried_docker_pull(lines: list[str], pull_idx: int) -> bool:
    """Return True if the docker pull at pull_idx is guarded inside a retry loop with sleep."""
    raw_line = lines[pull_idx]
    code_part = raw_line.split("#", 1)[0]
    if not DOCKER_PULL_GUARDED_RE.search(code_part):
        return False
    pull_indent = len(raw_line) - len(raw_line.lstrip(" "))

    loop_start: int | None = None
    loop_indent: int | None = None
    if SHELL_LOOP_START_RE.match(code_part):
        loop_start = pull_idx
        loop_indent = pull_indent
    else:
        for idx in range(pull_idx - 1, max(-1, pull_idx - 25), -1):
            candidate = lines[idx]
            stripped = candidate.lstrip(" ")
            if not stripped or stripped.startswith("#"):
                continue
            cand_code = candidate.split("#", 1)[0]
            cand_indent = len(candidate) - len(stripped)
            if cand_indent <= pull_indent and SHELL_LOOP_DONE_RE.match(cand_code):
                break
            if cand_indent < pull_indent and SHELL_LOOP_START_RE.match(cand_code):
                loop_start = idx
                loop_indent = cand_indent
                break
            if cand_indent < pull_indent and (stripped.startswith("- ") or stripped.startswith("run:")):
                break

    if loop_start is None or loop_indent is None:
        return False

    done_idx: int | None = None
    for idx in range(pull_idx + 1, min(len(lines), pull_idx + 25)):
        candidate = lines[idx]
        stripped = candidate.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        cand_code = candidate.split("#", 1)[0]
        cand_indent = len(candidate) - len(stripped)
        if cand_indent == loop_indent and SHELL_LOOP_DONE_RE.match(cand_code):
            done_idx = idx
            break
        if cand_indent < loop_indent:
            break

    if done_idx is None:
        return False

    return any(
        SHELL_SLEEP_RE.search(lines[idx].split("#", 1)[0])
        for idx in range(loop_start, done_idx + 1)
        if not lines[idx].lstrip().startswith("#")
    )


def _check_workflow_job_timeouts(lines: list[str], label: str) -> list[str]:
    """Return errors for any job under top-level 'jobs:' that omits job-level 'timeout-minutes'."""
    errors: list[str] = []
    in_jobs = False
    job_indent: int | None = None
    current_job: str | None = None
    current_job_lineno = 0
    prop_indent: int | None = None
    has_timeout = False
    is_reusable_call = False

    def _finalize_job() -> None:
        if current_job is not None and not has_timeout and not is_reusable_call:
            errors.append(f"{label}:{current_job_lineno}: job {current_job!r} must declare 'timeout-minutes'")

    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        code_part = raw_line.split("#", 1)[0]
        indent = len(raw_line) - len(stripped)

        if not in_jobs:
            if indent == 0 and re.match(r"^jobs:\s*$", code_part):
                in_jobs = True
            continue

        if indent == 0:
            _finalize_job()
            in_jobs = False
            current_job = None
            break

        if job_indent is None:
            job_indent = indent

        if indent == job_indent:
            _finalize_job()
            m = YAML_KEY_RE.match(code_part)
            if m:
                current_job = m.group("key")
                current_job_lineno = lineno
                prop_indent = None
                has_timeout = False
                is_reusable_call = False
            else:
                current_job = None
            continue

        if current_job is not None and indent > job_indent:
            if prop_indent is None:
                prop_indent = indent
            if indent == prop_indent:
                m = YAML_KEY_RE.match(code_part)
                if m:
                    key = m.group("key")
                    rest = m.group("rest").strip()
                    if key == "timeout-minutes" and rest:
                        has_timeout = True
                    elif key == "uses" and rest:
                        is_reusable_call = True

    if in_jobs:
        _finalize_job()
    return errors


def _check_workflow_pr_labeled_trigger(lines: list[str], label: str) -> list[str]:
    """Require 'labeled' in on.pull_request.types when a workflow checks PR labels."""
    first_guard_lineno: int | None = None
    for lineno, raw_line in enumerate(lines, 1):
        if raw_line.lstrip().startswith("#"):
            continue
        if PR_LABEL_GUARD_RE.search(raw_line.split("#", 1)[0]):
            first_guard_lineno = lineno
            break
    if first_guard_lineno is None:
        return []

    in_on = False
    on_child_indent: int | None = None
    pr_lineno: int | None = None
    pr_indent: int | None = None
    in_pr = False
    in_types = False
    types_indent: int | None = None
    has_labeled = False

    for lineno, raw_line in enumerate(lines, 1):
        stripped = raw_line.lstrip(" ")
        if not stripped or stripped.startswith("#"):
            continue
        code_part = raw_line.split("#", 1)[0]
        indent = len(raw_line) - len(stripped)

        if not in_on:
            if indent == 0 and re.match(r"^['\"]?on['\"]?:\s*$", code_part):
                in_on = True
            continue

        if indent == 0:
            break

        if on_child_indent is None:
            on_child_indent = indent

        if in_types and types_indent is not None:
            if indent > types_indent:
                if re.match(r"^-\s*['\"]?labeled['\"]?\s*$", stripped.split("#", 1)[0]):
                    has_labeled = True
                continue
            in_types = False

        if in_pr and pr_indent is not None:
            if indent <= pr_indent:
                in_pr = False
            else:
                m = YAML_KEY_RE.match(code_part)
                if m and m.group("key") == "types":
                    rest = m.group("rest").strip()
                    if rest:
                        if LABELED_WORD_RE.search(rest):
                            has_labeled = True
                    else:
                        in_types = True
                        types_indent = indent
                continue

        if indent == on_child_indent:
            m = YAML_KEY_RE.match(code_part)
            if m and m.group("key") == "pull_request":
                pr_lineno = lineno
                pr_indent = indent
                in_pr = True

    if has_labeled:
        return []

    report_lineno = pr_lineno if pr_lineno is not None else first_guard_lineno
    return [
        f"{label}:{report_lineno}: workflow checks github.event.pull_request.labels "
        "but 'on.pull_request.types' omits 'labeled'"
    ]


def check_workflow_pinning_source(source: str, label: str) -> list[str]:
    """Reject unpinned GitHub Actions, :latest container tags, unverified downloads, and workflow drift."""
    errors: list[str] = []
    lines = source.splitlines()
    non_comment_lines = [line.split("#", 1)[0] for line in lines if not line.lstrip().startswith("#")]
    has_sha256_check = any("sha256sum" in line for line in non_comment_lines)
    for lineno, raw_line in enumerate(lines, 1):
        if raw_line.lstrip().startswith("#"):
            continue
        code_part = raw_line.split("#", 1)[0]
        uses_match = WORKFLOW_USES_RE.match(raw_line)
        if uses_match:
            ref = uses_match.group(1).strip("\"'")
            if ref.startswith("./"):
                continue
            if ref.startswith("docker://"):
                if LATEST_TAG_RE.search(ref) or not IMAGE_DIGEST_RE.search(ref):
                    errors.append(f"{label}:{lineno}: docker action {ref!r} must be pinned by @sha256 digest")
                continue
            if "@" not in ref or not FULL_COMMIT_SHA_RE.fullmatch(ref.rsplit("@", 1)[1]):
                errors.append(
                    f"{label}:{lineno}: unpinned GitHub Action {ref!r} — "
                    "pin to a 40-character commit SHA with a trailing version comment"
                )
        if LATEST_TAG_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: mutable ':latest' container tag is forbidden — "
                "pin an explicit tag and @sha256 digest"
            )
        if UNVERIFIED_PIPE_SH_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: unverified remote script execution is forbidden — "
                "download a version-pinned binary and verify its SHA256 checksum"
            )
        gh_match = GH_RELEASE_DOWNLOAD_RE.search(code_part)
        if gh_match:
            args = gh_match.group("args").strip()
            if not args or args.startswith("-"):
                errors.append(f"{label}:{lineno}: 'gh release download' must pin an explicit release tag")
            if not has_sha256_check:
                errors.append(
                    f"{label}:{lineno}: 'gh release download' must verify downloaded artifacts with sha256sum"
                )
        if UBUNTU_LATEST_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: floating 'ubuntu-latest' runner is forbidden — "
                "pin an explicit version such as 'ubuntu-24.04'"
            )
        if DOCKER_PULL_RE.search(code_part) and not _is_retried_docker_pull(lines, lineno - 1):
            errors.append(
                f"{label}:{lineno}: bare 'docker pull' must be wrapped in a retry loop with backoff"
            )
        if REFRESH_CHECKSUMS_FLAG_RE.search(code_part):
            errors.append(
                f"{label}:{lineno}: '--refresh-checksums' is forbidden in CI workflows — "
                "upstream archive digests must be pinned and verified fail-closed"
            )
    errors.extend(_check_workflow_job_timeouts(lines, label))
    errors.extend(_check_workflow_pr_labeled_trigger(lines, label))
    return errors


def scan_workflow_pinning(root: pathlib.Path) -> list[str]:
    """Fail if GitHub Actions workflows use floating refs, :latest images, or unverified downloads."""
    errors: list[str] = []
    for path in _iter_tracked_files(root, (".github/workflows",)):
        if path.suffix not in {".yml", ".yaml"}:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        errors.extend(check_workflow_pinning_source(text, rel))
    return errors


def _parse_pyproject_readme_and_excludes(source: str) -> tuple[str | None, list[str]]:
    """Extract [project].readme path and [tool.maturin].exclude patterns using stdlib only."""
    if sys.version_info >= (3, 11):
        import tomllib

        data = tomllib.loads(source)
        raw_readme = data.get("project", {}).get("readme")
        readme: str | None = None
        if isinstance(raw_readme, str):
            readme = raw_readme.strip()
        elif isinstance(raw_readme, dict) and isinstance(raw_readme.get("file"), str):
            readme = raw_readme["file"].strip()
        raw_excludes = data.get("tool", {}).get("maturin", {}).get("exclude", [])
        excludes: list[str] = []
        if isinstance(raw_excludes, list):
            for item in raw_excludes:
                if isinstance(item, str) and item.strip():
                    excludes.append(item.strip())
                elif isinstance(item, dict) and isinstance(item.get("path"), str) and item["path"].strip():
                    excludes.append(item["path"].strip())
        return readme, excludes
    readme = None
    excludes = []
    section = ""
    collecting = False
    buf: list[str] = []
    for raw_line in source.splitlines():
        code = raw_line.split("#", 1)[0].strip()
        if not code:
            continue
        if code.startswith("[") and not collecting:
            section = code
            continue
        if section == "[project]" and readme is None and code.startswith("readme"):
            m = re.search(r'"([^"]+)"|\'([^\']+)\'', code)
            if m:
                readme = (m.group(1) or m.group(2) or "").strip()
        elif section == "[tool.maturin]":
            if not collecting and re.match(r"^exclude\s*=", code):
                rhs = code.split("=", 1)[1].strip()
                buf = [rhs]
                collecting = "]" not in rhs
                if not collecting:
                    for g1, g2 in re.findall(r'"([^"]+)"|\'([^\']+)\'', " ".join(buf)):
                        val = (g1 or g2).strip()
                        if val:
                            excludes.append(val)
            elif collecting:
                buf.append(code)
                if "]" in code:
                    collecting = False
                    for g1, g2 in re.findall(r'"([^"]+)"|\'([^\']+)\'', " ".join(buf)):
                        val = (g1 or g2).strip()
                        if val:
                            excludes.append(val)
    return readme, excludes


def _maturin_exclude_matches_path(pattern: str, rel_path: str) -> bool:
    """Return True if a [tool.maturin].exclude glob pattern matches a normalized relative path."""
    pat = pattern.strip().lstrip("./")
    if not pat:
        return False
    if pat == rel_path or fnmatch.fnmatchcase(rel_path, pat):
        return True
    if pat.startswith("**/") and fnmatch.fnmatchcase(rel_path, pat[3:]):
        return True
    return False


def check_pyproject_sdist_source(source: str, label: str = "pyproject.toml") -> list[str]:
    """Reject [tool.maturin].exclude patterns that exclude [project].readme from sdists."""
    readme, excludes = _parse_pyproject_readme_and_excludes(source)
    if not readme:
        return []
    readme_norm = readme.lstrip("./")
    errors: list[str] = []
    for pat in excludes:
        if _maturin_exclude_matches_path(pat, readme_norm):
            errors.append(
                f"{label}: [tool.maturin].exclude pattern {pat!r} excludes [project].readme "
                f"({readme_norm!r}) — remove it or exclude specific non-package files instead"
            )
    return errors


def scan_pyproject_sdist(root: pathlib.Path) -> list[str]:
    """Fail if pyproject.toml excludes [project].readme via [tool.maturin].exclude."""
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return []
    return check_pyproject_sdist_source(
        pyproject.read_text(encoding="utf-8", errors="ignore"), "pyproject.toml"
    )


def _extract_workflow_job_blocks(source: str) -> dict[str, list[str]]:
    """Extract top-level job blocks under `jobs:` keyed by job ID."""
    blocks: dict[str, list[str]] = {}
    in_jobs = False
    current_job: str | None = None
    for raw_line in source.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if indent == 0:
            in_jobs = stripped == "jobs:"
            current_job = None
            continue
        if not in_jobs:
            continue
        if indent == 2 and stripped.endswith(":"):
            current_job = stripped[:-1].strip()
            blocks[current_job] = []
            continue
        if current_job is not None:
            blocks[current_job].append(raw_line)
    return blocks


def _job_needs_includes(job_lines: list[str], target: str) -> bool:
    """Return True if a workflow job's `needs:` clause references `target`."""
    for idx, line in enumerate(job_lines):
        stripped = line.split("#", 1)[0].strip()
        if not stripped.startswith("needs:"):
            continue
        rest = stripped.split(":", 1)[1].strip()
        if rest:
            if rest.startswith("[") and rest.endswith("]"):
                items = [item.strip().strip("\"'") for item in rest[1:-1].split(",")]
                return target in items
            return rest.strip("\"'") == target
        base_indent = len(line) - len(line.lstrip(" "))
        for follow in job_lines[idx + 1 :]:
            f_stripped = follow.split("#", 1)[0].strip()
            if not f_stripped:
                continue
            f_indent = len(follow) - len(follow.lstrip(" "))
            if f_indent <= base_indent:
                break
            if f_stripped.startswith("-"):
                item = f_stripped[1:].strip().strip("\"'")
                if item == target:
                    return True
    return False


def check_sdist_workflow_source(
    source: str,
    label: str = ".github/workflows/build-wheels.yml",
) -> list[str]:
    """Verify build-wheels.yml builds/uploads sdist and wires publish + provenance attestation."""
    errors: list[str] = []
    jobs = _extract_workflow_job_blocks(source)
    sdist_lines = jobs.get("build_sdist")
    if sdist_lines is None:
        errors.append(f"{label}: missing required 'build_sdist' job")
    else:
        sdist_text = "\n".join(sdist_lines)
        if "maturin sdist" not in sdist_text:
            errors.append(f"{label}: job 'build_sdist' must run 'maturin sdist'")
        if not re.search(r"(?m)^\s*name:\s*sdist\s*$", sdist_text):
            errors.append(f"{label}: job 'build_sdist' must upload artifact named 'sdist'")
        if "dist/*.tar.gz" not in sdist_text:
            errors.append(f"{label}: job 'build_sdist' must upload 'dist/*.tar.gz'")

    publish_lines = jobs.get("publish")
    if publish_lines is None:
        errors.append(f"{label}: missing required 'publish' job")
    else:
        if not _job_needs_includes(publish_lines, "build_sdist"):
            errors.append(f"{label}: job 'publish' must include 'build_sdist' in 'needs'")
        publish_text = "\n".join(publish_lines)
        if "actions/attest-build-provenance" not in publish_text:
            errors.append(f"{label}: job 'publish' must attest build provenance")
        elif "artifacts/*.tar.gz" not in publish_text:
            errors.append(
                f"{label}: job 'publish' actions/attest-build-provenance must include 'artifacts/*.tar.gz'"
            )
    return errors


def scan_sdist_workflow(root: pathlib.Path) -> list[str]:
    """Fail if .github/workflows/build-wheels.yml omits sdist build, publish, or attestation wiring."""
    wf = root / ".github" / "workflows" / "build-wheels.yml"
    if not wf.is_file():
        return []
    return check_sdist_workflow_source(
        wf.read_text(encoding="utf-8", errors="ignore"),
        ".github/workflows/build-wheels.yml",
    )


def check_upstream_checksums_source(
    source: str,
    label: str = "tools/update_region_packs.py",
) -> list[str]:
    """Verify every UPSTREAM_SOURCES and TIER2_SOURCES entry pins a 64-char lowercase hex sha256."""
    try:
        tree = ast.parse(source, filename=label)
    except SyntaxError as exc:
        return [f"{label}:{exc.lineno or 1}: syntax error while scanning upstream checksums: {exc.msg}"]

    catalogs: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if node.target.id in UPSTREAM_SOURCE_CATALOGS:
                catalogs[node.target.id] = node.value
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in UPSTREAM_SOURCE_CATALOGS:
                    catalogs[target.id] = node.value

    errors: list[str] = []
    for catalog_name in UPSTREAM_SOURCE_CATALOGS:
        value = catalogs.get(catalog_name)
        if value is None:
            errors.append(f"{label}: missing required upstream catalog {catalog_name!r}")
            continue
        if not isinstance(value, ast.Dict) or not value.keys:
            errors.append(f"{label}:{value.lineno}: {catalog_name} must be a non-empty dict literal")
            continue
        for key_node, entry_node in zip(value.keys, value.values):
            if key_node is None or not (
                isinstance(key_node, ast.Constant) and isinstance(key_node.value, str)
            ):
                errors.append(
                    f"{label}:{entry_node.lineno}: {catalog_name} entries must use string literal keys"
                )
                continue
            source_key = key_node.value
            if not isinstance(entry_node, ast.Dict):
                errors.append(
                    f"{label}:{entry_node.lineno}: {catalog_name}[{source_key!r}] must be a dict literal"
                )
                continue
            sha_node: ast.expr | None = None
            for field_key, field_val in zip(entry_node.keys, entry_node.values):
                if isinstance(field_key, ast.Constant) and field_key.value == "sha256":
                    sha_node = field_val
                    break
            if sha_node is None:
                errors.append(
                    f"{label}:{entry_node.lineno}: {catalog_name}[{source_key!r}] is missing a 'sha256' digest"
                )
                continue
            if not (
                isinstance(sha_node, ast.Constant)
                and isinstance(sha_node.value, str)
                and SHA256_HEX_RE.fullmatch(sha_node.value)
            ):
                errors.append(
                    f"{label}:{sha_node.lineno}: {catalog_name}[{source_key!r}] must pin a "
                    "64-character lowercase hex 'sha256' string"
                )
    return errors


def scan_upstream_checksums(root: pathlib.Path) -> list[str]:
    """Fail if tools/update_region_packs.py omits or invalidates any upstream archive sha256."""
    script = root / "tools" / "update_region_packs.py"
    if not script.is_file():
        return []
    return check_upstream_checksums_source(
        script.read_text(encoding="utf-8", errors="ignore"),
        "tools/update_region_packs.py",
    )


def run_all(root: pathlib.Path, base_ref: str | None = None) -> list[str]:
    """Run all guardrail checks and return diagnostic messages."""
    errors: list[str] = []
    errors.extend(scan_bytecode_and_cache(root))
    errors.extend(scan_privacy_and_local_paths(root))
    errors.extend(scan_lazy_imports(root))
    errors.extend(scan_internal_lib_helper_names(root))
    errors.extend(scan_test_filename_issue_suffixes(root))
    errors.extend(scan_roadmap_stage_filenames(root))
    errors.extend(scan_rust_allow_attributes(root))
    errors.extend(scan_bare_rayon_usage(root))
    errors.extend(scan_workflow_pinning(root))
    errors.extend(scan_upstream_checksums(root))
    errors.extend(scan_pyproject_sdist(root))
    errors.extend(scan_sdist_workflow(root))
    if base_ref:
        errors.extend(scan_pr_diff(root, base_ref))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-ref",
        default=None,
        help="Optional git base ref (e.g. origin/main) for PR-diff added-line checks.",
    )
    parser.add_argument(
        "--strict-oversized",
        action="store_true",
        help="Promote oversized-file PR growth advisories (>3000 LOC) to errors.",
    )
    parser.add_argument(
        "--cpd",
        action="store_true",
        help="Run multiprocess rolling-hash copy-paste duplication check on src/ and rust/.",
    )
    parser.add_argument("--cpd-threshold", type=float, default=2.0, help="Max allowed duplication %%.")
    parser.add_argument("--cpd-min-lines", type=int, default=30, help="Minimum lines per clone.")
    parser.add_argument("--cpd-min-tokens", type=int, default=120, help="Minimum tokens per clone.")
    parser.add_argument("--cpd-workers", type=int, default=0, help="Worker processes (0 = auto).")
    parser.add_argument("--cpd-summary", default=None, help="Optional Markdown summary output file.")
    args = parser.parse_args(argv)
    root = pathlib.Path(__file__).resolve().parent.parent
    errors = run_all(root, base_ref=args.base_ref)
    if args.base_ref:
        for advisory in collect_oversized_file_advisories(root, args.base_ref):
            if args.strict_oversized:
                errors.append(advisory)
            else:
                print(f"ADVISORY: {advisory}")
    if args.cpd:
        _, cpd_errors = run_cpd(
            root,
            min_lines=args.cpd_min_lines,
            min_tokens=args.cpd_min_tokens,
            threshold=args.cpd_threshold,
            workers=args.cpd_workers or None,
            summary_path=args.cpd_summary,
        )
        errors.extend(cpd_errors)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    suffix = f" (diff base={args.base_ref})" if args.base_ref else ""
    print(f"CI_GUARDRAILS_OK{suffix}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
