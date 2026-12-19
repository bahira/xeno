"""Generate docs/data/CLAIMS.md from every docs/data/claims_*.json manifest.

Single source of truth: the numbers live in the JSON (validated by
tests/test_bench_regression.py); this file only renders them. Never edit
CLAIMS.md by hand.

    python docs/data/gen_claims_md.py          # write CLAIMS.md
    python docs/data/gen_claims_md.py --check  # exit 1 if CLAIMS.md is stale (CI)
"""
import glob
import json
import os
import sys

DATA = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(DATA, "CLAIMS.md")


def render():
    lines = [
        "# Archived claims (generated - do not edit)",
        "",
        "Generated from `claims_*.json` by `docs/data/gen_claims_md.py`.",
        "Edit the JSON, not this file. Each number is checked against its",
        "`expected_range` by `tests/test_bench_regression.py`.",
        "",
    ]
    total = 0
    for path in sorted(glob.glob(os.path.join(DATA, "claims_*.json"))):
        doc = json.load(open(path, encoding="utf-8"))
        name = os.path.basename(path)
        commit = f" (commit {doc['commit']})" if doc.get("commit") else ""
        lines.append(f"## `{name}` - {doc.get('date', '?')}{commit}")
        lines.append("")
        if doc.get("machine"):
            lines.append(f"Machine: {doc['machine']}")
            lines.append("")
        lines.append("| metric | value | unit | expected range | command |")
        lines.append("|---|---:|---|---|---|")
        for e in doc.get("entries", []):
            lo, hi = e["expected_range"]
            cmd = str(e["command"]).replace("|", "\\|")
            lines.append(
                f"| `{e['metric']}` | {e['value']} | {e['unit']} | [{lo}, {hi}] | `{cmd}` |"
            )
            total += 1
        lines.append("")
    lines.append(f"Total: {total} claims.")
    lines.append("")
    return "\n".join(lines)


def main():
    text = render()
    if "--check" in sys.argv:
        current = open(OUT, encoding="utf-8").read() if os.path.exists(OUT) else ""
        if current != text:
            print(f"DRIFT: {OUT} is stale - run python docs/data/gen_claims_md.py")
            return 1
        print(f"OK: {OUT} matches the manifests")
        return 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
