"""Cross-repo Trust Ledger: every claim gets a source and a machine verdict.

Ingests the claim registries of the ecosystem, normalises them to one row each,
replays what this machine can replay, and renders a single self-contained HTML
dashboard where no row is TRUE without a replay inside its archived range.

Sources:
  - local claims manifests (docs/data/claims_*.json, schema in docs/data/README.md)
  - a cross-repo claim index (bahira/experiments docs/ecosystem/claims.json:
    [{repo, file, line, text, verdict}], verdict in TRUE/FALSE/MEASURED/UNVERIFIABLE)

Verdicts: REPLAYED_MATCH, REPLAYED_MISMATCH, ARCHIVED, OUT_OF_RANGE, REPORTED.
Exit code 1 if any OUT_OF_RANGE or REPLAYED_MISMATCH.

Usage:
  python tools/trust_ledger.py --out trust_ledger.html --xeno-bin path/to/xeno.exe \
      --ecosystem path/to/claims.json
"""
import argparse
import glob
import html
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RATIO_RE = re.compile(r"ratio\s+([0-9.]+)x")
CLI_RE = re.compile(r"^\S*xeno(?:\.exe)?\s+(.+)$")


def load_manifests(pattern):
    rows = []
    for p in sorted(glob.glob(pattern)):
        doc = json.load(open(p, encoding="utf-8-sig"))
        for e in doc.get("entries", []):
            lo, hi = e["expected_range"]
            rows.append(dict(
                repo="xeno", source=f"{os.path.basename(p)}:{e['metric']}",
                claim=e["metric"], detail=e.get("output", ""),
                value=e["value"], unit=e.get("unit", ""), lo=lo, hi=hi,
                command=e.get("command", ""), kind="manifest"))
    return rows


def load_reported(path):
    rows = []
    for e in json.load(open(path, encoding="utf-8-sig")):
        rows.append(dict(
            repo=e.get("repo", "?"), source=f"{e.get('repo', '?')}/{e.get('file', '?')}:{e.get('line', '?')}",
            claim=e.get("verdict", "?"), detail=e.get("text", ""),
            value=None, unit="", lo=None, hi=None, command="", kind="reported"))
    return rows


def replay(row, xeno_bin, cache):
    """Run a registered CLI claim and return the measured ratio, or None."""
    m = CLI_RE.match(row["command"])
    if not m or not xeno_bin or not os.path.exists(xeno_bin):
        return None
    args = m.group(1)
    key = (xeno_bin, args)
    if key not in cache:
        try:
            r = subprocess.run([xeno_bin] + args.split(), capture_output=True,
                               text=True, encoding="utf-8", errors="replace", timeout=900)
            hit = RATIO_RE.search(r.stdout + r.stderr)
            cache[key] = float(hit.group(1)) if hit else None
        except (OSError, subprocess.TimeoutExpired):
            cache[key] = None
    return cache[key]


def decide(row, xeno_bin, cache):
    if row["kind"] == "reported":
        return "REPORTED", None
    rep = replay(row, xeno_bin, cache)
    if rep is not None:
        return ("REPLAYED_MATCH" if row["lo"] <= rep <= row["hi"] else "REPLAYED_MISMATCH"), rep
    return ("ARCHIVED" if row["lo"] <= row["value"] <= row["hi"] else "OUT_OF_RANGE"), None


BADGE = {"REPLAYED_MATCH": "#1a7f37", "ARCHIVED": "#57606a", "REPORTED": "#6639ba",
         "OUT_OF_RANGE": "#cf222e", "REPLAYED_MISMATCH": "#cf222e"}


def render(rows, out):
    counts = {}
    repos = set()
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
        repos.add(r["repo"])
    replayed = counts.get("REPLAYED_MATCH", 0) + counts.get("REPLAYED_MISMATCH", 0)
    bad = counts.get("OUT_OF_RANGE", 0) + counts.get("REPLAYED_MISMATCH", 0)
    stat = " ".join(f"<b>{counts.get(k, 0)}</b> {k}" for k in
                    ("REPLAYED_MATCH", "REPLAYED_MISMATCH", "ARCHIVED", "OUT_OF_RANGE", "REPORTED"))
    body = []
    for r in sorted(rows, key=lambda r: (r["repo"], r["source"], r["claim"])):
        val = "-" if r["value"] is None else f"{r['value']} {r['unit']}"
        rng = "-" if r["lo"] is None else f"[{r['lo']}, {r['hi']}]"
        extra = "" if r["rep"] is None else f" replayed <b>{r['rep']}</b>"
        detail = html.escape(r["detail"][:140])
        body.append(
            f"<tr><td><span class=b style='background:{BADGE[r['verdict']]}'>{r['verdict']}</span></td>"
            f"<td>{html.escape(r['repo'])}</td><td><code>{html.escape(r['claim'])}</code></td>"
            f"<td class=n>{html.escape(val)}</td><td class=n>{html.escape(rng)}</td>"
            f"<td class=d>{detail}{extra}</td><td><code>{html.escape(r['source'])}</code></td></tr>")
    doc = f"""<!doctype html><meta charset=utf-8><title>XENO Trust Ledger</title>
<style>
body{{font:13px system-ui,sans-serif;margin:2em;background:#0d1117;color:#c9d1d9}}
h1{{color:#e6edf3}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #21262d;padding:4px 8px;text-align:left;vertical-align:top}}
.b{{color:#fff;border-radius:4px;padding:1px 6px;font-size:11px;white-space:nowrap}}
.n{{white-space:nowrap}} .d{{max-width:46em;color:#8b949e}} code{{color:#79c0ff}}
</style>
<h1>XENO Trust Ledger</h1>
<p>{len(rows)} claims from {len(repos)} repos and {sum(1 for r in rows if r['kind']=='manifest')} archived manifest entries.
{replayed} replayed on this machine, {bad} contradiction(s). A row is TRUE only via a replay inside its archived range.</p>
<p>{stat}</p>
<table><tr><th>verdict</th><th>repo</th><th>claim</th><th>value</th><th>range</th><th>detail</th><th>source</th></tr>
{''.join(body)}
</table>
"""
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(doc)
    return len(doc), counts, bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifests", default=os.path.join(ROOT, "docs", "data", "claims_*.json"))
    ap.add_argument("--ecosystem", help="cross-repo claim index JSON (experiments docs/ecosystem/claims.json)")
    ap.add_argument("--xeno-bin", help="xeno CLI binary used to replay registered CLI claims")
    ap.add_argument("--out", default=os.path.join(ROOT, "trust_ledger.html"))
    a = ap.parse_args()
    rows = load_manifests(a.manifests)
    if a.ecosystem:
        rows += load_reported(a.ecosystem)
    cache = {}
    for r in rows:
        r["verdict"], r["rep"] = decide(r, a.xeno_bin, cache)
    size, counts, bad = render(rows, a.out)
    print(f"rows={len(rows)} replayed={counts.get('REPLAYED_MATCH', 0)} "
          f"mismatch={counts.get('REPLAYED_MISMATCH', 0)} archived={counts.get('ARCHIVED', 0)} "
          f"out_of_range={counts.get('OUT_OF_RANGE', 0)} reported={counts.get('REPORTED', 0)}")
    print(f"wrote {a.out} ({size / 1024:.1f} KB)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
