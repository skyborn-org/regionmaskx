#!/usr/bin/env python3
"""Zero-rebuild ELF section, symbol-prefix, Rayon-count, and wheel-size profiler."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import dataclass
import hashlib
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.dont_write_bytecode = True

TRACKED_SECTIONS = frozenset({".text", ".rodata", ".eh_frame", ".gcc_except_table", ".data"})
SECTION_LINE_RE = re.compile(r"^(\.[A-Za-z0-9_.-]+)\s+(\d+)\s+")


@dataclass(frozen=True)
class SymbolProfile:
    """Aggregated symbol metrics extracted from one shared object."""

    total_syms: int
    total_bytes: int
    rayon_syms: int
    rayon_bytes: int
    top_prefixes: tuple[tuple[str, int, int], ...]


def parse_section_sizes(output: str) -> dict[str, int]:
    """Parse `size -A` / `llvm-size -A` section size output."""
    sections: dict[str, int] = {}
    for raw in output.splitlines():
        m = SECTION_LINE_RE.match(raw.strip())
        if not m:
            continue
        name, size_str = m.group(1), m.group(2)
        if name in TRACKED_SECTIONS:
            sections[name] = int(size_str)
    return sections


def _symbol_prefix(sym: str) -> str:
    head = sym.split("<", 1)[0]
    if "::" in head:
        return "::".join(head.split("::")[:2])
    return head[:64]


def parse_nm_output(output: str, *, top_n: int = 10) -> SymbolProfile:
    """Aggregate defined symbol counts, Rayon footprint, and top prefixes from `nm -S` output."""
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    total_syms = 0
    total_bytes = 0
    rayon_syms = 0
    rayon_bytes = 0
    for raw in output.splitlines():
        parts = raw.strip().split(None, 3)
        if len(parts) < 4:
            continue
        try:
            sz = int(parts[1])
        except ValueError:
            continue
        sym = parts[3]
        total_syms += 1
        total_bytes += sz
        if "rayon" in sym:
            rayon_syms += 1
            rayon_bytes += sz
        prefix = _symbol_prefix(sym)
        totals[prefix] += sz
        counts[prefix] += 1
    top = tuple((k, totals[k], counts[k]) for k, _ in totals.most_common(top_n))
    return SymbolProfile(
        total_syms=total_syms,
        total_bytes=total_bytes,
        rayon_syms=rayon_syms,
        rayon_bytes=rayon_bytes,
        top_prefixes=top,
    )


def _format_markdown(
    *,
    so_path: pathlib.Path | None,
    so_bytes: int | None,
    wheel_path: pathlib.Path | None,
    wheel_bytes: int | None,
    sections: dict[str, int],
    profile: SymbolProfile | None,
    max_rayon_syms: int | None,
    max_wheel_bytes: int | None,
) -> str:
    lines = ["### Rust Binary & Symbol Profile", ""]
    if wheel_path is not None and wheel_bytes is not None:
        cap_note = f" (cap: {max_wheel_bytes:,} B)" if max_wheel_bytes is not None else ""
        lines.append(
            f"- **Wheel**: `{wheel_path.name}` — **{wheel_bytes:,} B** ({wheel_bytes / 1048576:.2f} MiB){cap_note}"
        )
    if so_path is not None and so_bytes is not None:
        lines.append(f"- **Extension**: `{so_path.name}` — **{so_bytes:,} B** ({so_bytes / 1048576:.2f} MiB)")
    if sections:
        parts = [f"`{k}` {v / 1024:.1f} KiB" for k, v in sorted(sections.items())]
        lines.append("- **Sections**: " + ", ".join(parts))
    if profile is not None:
        sym_pct = 100.0 * profile.rayon_syms / max(profile.total_syms, 1)
        byte_pct = 100.0 * profile.rayon_bytes / max(profile.total_bytes, 1)
        cap_note = f" (cap: {max_rayon_syms})" if max_rayon_syms is not None else ""
        lines.append(
            f"- **Symbols**: {profile.total_syms:,} total ({profile.total_bytes / 1024:.1f} KiB); "
            f"**Rayon**: {profile.rayon_syms:,} ({sym_pct:.1f}%) / "
            f"{profile.rayon_bytes / 1024:.1f} KiB ({byte_pct:.1f}%){cap_note}"
        )
        if profile.top_prefixes:
            lines.extend(
                [
                    "",
                    "| Prefix | Size (KiB) | Symbols |",
                    "| --- | ---: | ---: |",
                ]
            )
            for prefix, nbytes, nsyms in profile.top_prefixes:
                lines.append(f"| `{prefix}` | {nbytes / 1024:.1f} | {nsyms} |")
    lines.append("")
    return "\n".join(lines)


def strip_wheel_extensions(wheel_path: pathlib.Path, *, strip_bin: str) -> int:
    """Strip .so extensions inside a wheel archive and refresh .dist-info/RECORD hashes."""
    stripped_count = 0
    tmp_wheel = wheel_path.with_name(wheel_path.name + ".tmp")
    try:
        with zipfile.ZipFile(wheel_path, "r") as zin:
            infos = zin.infolist()
            updated_records: dict[str, tuple[str, int]] = {}
            record_info: zipfile.ZipInfo | None = None
            with zipfile.ZipFile(tmp_wheel, "w", compression=zipfile.ZIP_DEFLATED) as zout:
                for info in infos:
                    if info.filename.endswith(".dist-info/RECORD"):
                        record_info = info
                        continue
                    data = zin.read(info.filename)
                    if info.filename.endswith(".so") and info.filename.startswith("regionmaskx/"):
                        with tempfile.NamedTemporaryFile(
                            suffix=".so", dir=wheel_path.parent, delete=False
                        ) as tf:
                            tf.write(data)
                            tmp_so = pathlib.Path(tf.name)
                        try:
                            subprocess.run([strip_bin, "--strip-unneeded", str(tmp_so)], check=True)
                            data = tmp_so.read_bytes()
                        finally:
                            tmp_so.unlink(missing_ok=True)
                        digest = (
                            base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                            .rstrip(b"=")
                            .decode("ascii")
                        )
                        updated_records[info.filename] = (f"sha256={digest}", len(data))
                        stripped_count += 1
                    zout.writestr(info, data)
                if record_info is not None:
                    rec_lines = zin.read(record_info.filename).decode("utf-8").splitlines()
                    new_lines: list[str] = []
                    for line in rec_lines:
                        parts = line.split(",", 2)
                        if parts and parts[0] in updated_records:
                            h, n = updated_records[parts[0]]
                            new_lines.append(f"{parts[0]},{h},{n}")
                        else:
                            new_lines.append(line)
                    zout.writestr(record_info, ("\n".join(new_lines) + "\n").encode("utf-8"))
        tmp_wheel.replace(wheel_path)
    except Exception:
        tmp_wheel.unlink(missing_ok=True)
        raise
    return stripped_count


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--so", type=pathlib.Path, default=None, help="Path to built extension (.so).")
    parser.add_argument("--wheel", type=pathlib.Path, default=None, help="Path to built wheel (.whl).")
    parser.add_argument(
        "--strip-wheel",
        action="store_true",
        help="Strip .so files inside --wheel in place (updating RECORD) before checking wheel size.",
    )
    parser.add_argument(
        "--max-rayon-syms", type=int, default=None, help="Fail if Rayon symbol count exceeds this cap."
    )
    parser.add_argument(
        "--require-symbols",
        action="store_true",
        help="Fail if nm is unavailable or returns zero defined symbols (prevents stripped-binary no-ops).",
    )
    parser.add_argument(
        "--max-wheel-bytes", type=int, default=None, help="Fail if wheel size exceeds this byte cap."
    )
    parser.add_argument(
        "--summary", type=pathlib.Path, default=None, help="Optional Markdown summary output file."
    )
    parser.add_argument("--top", type=int, default=10, help="Number of top symbol prefixes to print.")
    args = parser.parse_args(argv)

    errors: list[str] = []
    wheel_bytes: int | None = None
    if args.wheel is not None:
        if not args.wheel.is_file():
            print(f"ERROR: wheel not found: {args.wheel}", file=sys.stderr)
            return 1
        if args.strip_wheel:
            strip_bin = shutil.which("strip")
            if not strip_bin:
                print("ERROR: 'strip' is not available for --strip-wheel", file=sys.stderr)
                return 1
            n_stripped = strip_wheel_extensions(args.wheel, strip_bin=strip_bin)
            if n_stripped == 0:
                print(f"ERROR: no .so extensions found to strip in {args.wheel}", file=sys.stderr)
                return 1
        wheel_bytes = args.wheel.stat().st_size
        if args.max_wheel_bytes is not None and wheel_bytes > args.max_wheel_bytes:
            errors.append(
                f"wheel {args.wheel.name} size {wheel_bytes} B exceeds cap {args.max_wheel_bytes} B"
            )

    so_bytes: int | None = None
    sections: dict[str, int] = {}
    profile: SymbolProfile | None = None
    if args.so is not None:
        if not args.so.is_file():
            print(f"ERROR: extension not found: {args.so}", file=sys.stderr)
            return 1
        so_bytes = args.so.stat().st_size
        size_bin = shutil.which("size") or shutil.which("llvm-size")
        if size_bin:
            proc = subprocess.run([size_bin, "-A", str(args.so)], text=True, capture_output=True, check=False)
            if proc.returncode == 0:
                sections = parse_section_sizes(proc.stdout)
        nm_bin = shutil.which("nm") or shutil.which("llvm-nm")
        if nm_bin:
            nm_proc = subprocess.run(
                [nm_bin, "-S", "--defined-only", "--demangle", "--size-sort", "-t", "d", str(args.so)],
                text=True,
                capture_output=True,
                check=False,
            )
            if nm_proc.returncode == 0 and nm_proc.stdout.strip():
                profile = parse_nm_output(nm_proc.stdout, top_n=args.top)
                if args.require_symbols and profile.total_syms == 0:
                    errors.append(f"nm returned 0 defined symbols for {args.so} (binary may be stripped)")
                if (
                    args.max_rayon_syms is not None
                    and profile.total_syms > 0
                    and profile.rayon_syms > args.max_rayon_syms
                ):
                    errors.append(
                        f"Rayon symbol count {profile.rayon_syms} exceeds cap {args.max_rayon_syms}"
                    )
            elif args.require_symbols:
                detail = nm_proc.stderr.strip() or "no defined symbols"
                errors.append(
                    f"nm returned no usable symbols for {args.so} (exit={nm_proc.returncode}: {detail})"
                )
        elif args.require_symbols:
            errors.append("neither 'nm' nor 'llvm-nm' is available, cannot verify symbol counts")

    md = _format_markdown(
        so_path=args.so,
        so_bytes=so_bytes,
        wheel_path=args.wheel,
        wheel_bytes=wheel_bytes,
        sections=sections,
        profile=profile,
        max_rayon_syms=args.max_rayon_syms,
        max_wheel_bytes=args.max_wheel_bytes,
    )
    print(md, end="")
    if args.summary is not None:
        with args.summary.open("a", encoding="utf-8") as fh:
            fh.write(md + "\n")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("SYMBOL_PROFILE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
