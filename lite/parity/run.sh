#!/bin/sh
# Compare every checkpoint the Rust port writes with Python's.
#   lite/parity/run.sh DUMP_DIR      (made by lite/parity/dump.py)
set -e
here=$(cd "$(dirname "$0")" && pwd)
cargo build -q --release --manifest-path "$here/../Cargo.toml" --bin lite-parity
bin="$here/../target/release/lite-parity"
status=0
for doc in "$1"/*/; do
  "$bin" "$doc"
  for actual in "$doc"rust/*.json; do
    [ -e "$actual" ] || continue
    name=$(basename "$actual")
    printf '%s %s: ' "$(basename "$doc")" "$name"
    python3 -I "$here/compare.py" "$doc$name" "$actual" --limit 5 || status=1
  done
done
exit $status
