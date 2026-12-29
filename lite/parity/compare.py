"""Compare a Rust checkpoint with the Python one, field by field.

    python lite/parity/compare.py EXPECTED.json ACTUAL.json [--limit N]

Numbers match when equal, or within 1e-9 relative (libm may round a last bit
differently); an int and a float of the same value match. Prints the first
differences with their paths and exits 1 if there are any.
"""
from __future__ import annotations

import json
import sys


def same_number(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if a == b:
        return True
    return abs(a - b) <= 1e-9 * max(abs(a), abs(b))


def diff(a, b, path, out, limit):
    if len(out) >= limit:
        return
    num = (int, float)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, bool) and not isinstance(b, bool):
        if not same_number(a, b):
            out.append(f"{path}: {a!r} != {b!r}")
        return
    if type(a) is not type(b):
        out.append(f"{path}: {type(a).__name__} {str(a)[:80]} != {type(b).__name__} {str(b)[:80]}")
        return
    if isinstance(a, dict):
        for k in a.keys() | b.keys():
            if k not in a:
                out.append(f"{path}.{k}: missing in expected")
            elif k not in b:
                out.append(f"{path}.{k}: missing in actual")
            else:
                diff(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}")


if __name__ == "__main__":
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 20
    expected, actual = (json.load(open(p)) for p in sys.argv[1:3])
    out: list[str] = []
    diff(expected, actual, "$", out, limit)
    print("\n".join(out) if out else "identical")
    sys.exit(1 if out else 0)
