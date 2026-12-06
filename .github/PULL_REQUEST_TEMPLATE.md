## Summary

Describe the problem solved or improvement made by this pull request.

## Checklist

- [ ] Changes are cleanly scoped to this PR
- [ ] No local machine paths, private hostnames, `__pycache__`, `.pyc`, or `target/` artifacts committed
- [ ] `cargo fmt --check` passes
- [ ] `cargo clippy --workspace --all-targets -- -D warnings` passes
- [ ] `cargo test --release --workspace` passes
- [ ] `ruff check src tests tools` and `PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider` pass
- [ ] Strict lazy-import gate passes (`import regionmaskx` loads zero heavy optional dependencies)
- [ ] Compiled wheel is `<= 5.0 MiB` and has zero `libgdal`/`libgeos`/`libproj`/`libsqlite`/`libcurl`/`libzstd` linkage
