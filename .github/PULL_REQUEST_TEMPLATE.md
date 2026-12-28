## What this changes

## Checks

- [ ] `cargo fmt --check`
- [ ] `cargo clippy --workspace --all-targets --all-features -- -D warnings`
- [ ] `cargo test --workspace --release`

## If it touches a measurement

- [ ] The C1 witness stays bit-identical (`Q 0`, `SARSA 7700`, `MC 3850`), or the change says why not
- [ ] Any claimed figure is declared in `bench/claims*.tsv`
- [ ] No row of `bench/targets/` is rewritten
