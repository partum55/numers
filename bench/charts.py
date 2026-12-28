"""Charts and tables for the README from bench/readme.py's JSON. Needs only the standard library.

    python bench/charts.py                       bench/results.json -> docs/assets/*.svg and bench/results.md
    python bench/charts.py my-machine.json --size 10000000

The bar chart shows the operations people use most (POPULAR below), chosen before any timing and kept whether
numers is faster or slower on them; bench/results.md has every case.

Each chart comes in a light and a dark file, for GitHub's two themes:
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-sizes-dark.svg">
      <img src="docs/assets/bench-sizes-light.svg" alt="...">
    </picture>
"""

import argparse
import json
import math
import pathlib
from html import escape

ROOT = pathlib.Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("results", nargs="?", default=str(ROOT / "bench" / "results.json"))
parser.add_argument("--size", type=int, default=1_000_000, help="array size for the bar chart")
parser.add_argument("--lines", default="a + b,a.sum(),np.sort(a),np.exp(a)", help="cases for the size chart, at most 4")
parser.add_argument("--assets", default=str(ROOT / "docs" / "assets"))
args = parser.parse_args()

SANS = "-apple-system, BlinkMacSystemFont, 'Segoe UI', 'Noto Sans', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, 'SF Mono', Menlo, Consolas, 'Liberation Mono', monospace"
# GitHub's own text and border colours, and series colours checked for colour-blind separation on each surface.
THEMES = {
    "light": {"surface": "#ffffff", "text": "#1f2328", "muted": "#59636e", "grid": "#d1d9e0", "axis": "#818b98",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600"], "faster": "#257de0", "slower": "#ec4647"},
    "dark": {"surface": "#0d1117", "text": "#e6edf3", "muted": "#9198a1", "grid": "#3d444d", "axis": "#656c76",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05"], "faster": "#338ced", "slower": "#eb6263"},
}


# The most used operations, in the order a NumPy user meets them, with the label each gets on the chart.
POPULAR = {
    "a + b": "a + b",
    "a * b": "a * b",
    "a.sum()": "a.sum()",
    "a.mean()": "a.mean()",
    "a.std()": "a.std()",
    "a.max()": "a.max()",
    "np.where(a > b, a, b)": "np.where(a > b, a, b)",
    "a[a > 0.5]": "a[a > 0.5]",
    "np.cumsum(a)": "np.cumsum(a)",
    "np.sort(a)": "np.sort(a)",
    "np.median(a)": "np.median(a)",
    "np.unique(a)": "np.unique(a)",
    "np.exp(a)": "np.exp(a)",
    "np.log(a)": "np.log(a)",
    "np.sin(a)": "np.sin(a)",
    "np.sqrt(a)": "np.sqrt(a)",
    "a @ b": "A @ B",
    "np.linalg.solve(A, B)": "linalg.solve(A, B)",
    "np.linalg.inv(A)": "linalg.inv(A)",
    "np.linalg.svd(A)": "linalg.svd(A)",
    "np.fft.fft(a)": "np.fft.fft(a)",
    "rng.normal(0.0, 1.0, size=n)": "rng.normal(size=n)",
}


def speedup(row):
    return row["numpy"]["median"] / row["numers"]["median"]


def times(x):
    """A measured ratio: 3.712 -> '3.7×', 1.03 -> '1.03×', 0.384 -> '0.38×'."""
    return f"{x:.2f}×" if x < 2 else f"{x:.1f}×" if x < 10 else f"{x:.0f}×"


def tick(k):
    """The axis label for 2**k: '4×', '1×', '1/4×'."""
    return f"{2**k}×" if k >= 0 else f"1/{2**-k}×"


def short_size(n):
    for unit, div in (("M", 1_000_000), ("k", 1_000)):
        if n >= div:
            return f"{n // div}{unit}" if n % div == 0 else f"{n / div:g}{unit}"
    return str(n)


def log2_domain(values, pad=0):
    lo = min(math.floor(math.log2(min(values))), -1) - pad
    hi = max(math.ceil(math.log2(max(values))), 1) + pad
    return lo, hi


def footer(m):
    threads = "both on all of them" if m.get("numpy_blas_threads") == "default" else "both on 1"
    vm = ", virtual machine" if m.get("virtual_machine") else ""
    return (f"{m['cpu']}, {m['logical_cpus']} threads ({threads}{vm}) · Python {m['python']} · "
            f"NumPy {m['numpy']} · numers {m['numers']} · {m['date']}")


def svg(width, height, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
            f'role="img" aria-label="{escape(title)}" font-family="{SANS}">\n<title>{escape(title)}</title>\n'
            + "\n".join(body) + "\n</svg>\n")


def heading(t, title, subtitle, width):
    return [f'<text x="24" y="32" font-size="18" font-weight="600" fill="{t["text"]}">{escape(title)}</text>',
            f'<text x="24" y="54" font-size="13" fill="{t["muted"]}">{escape(subtitle)}</text>']


def sizes_chart(data, t, machine):
    """Speedup against array size, one line per case, named at its right end."""
    cases = [c.strip() for c in args.lines.split(",") if c.strip()][:4]
    series = {c: sorted((r["size"], speedup(r)) for r in data if r["case"] == c) for c in cases}
    series = {c: pts for c, pts in series.items() if pts}
    sizes = sorted({s for pts in series.values() for s, _ in pts})
    W, H, left, right, top, bottom = 820, 460, 70, 640, 84, 370
    lo, hi = log2_domain([v for pts in series.values() for _, v in pts])
    x = lambda s: left + (math.log10(s) - math.log10(sizes[0])) / (math.log10(sizes[-1]) - math.log10(sizes[0])) * (right - left)
    y = lambda v: bottom - (math.log2(v) - lo) / (hi - lo) * (bottom - top)
    body = heading(t, "Speedup over NumPy by array size", "float64, median of repeated runs. Above 1× numers is faster, below it slower.", W)
    for k in range(lo, hi + 1):
        v = 2.0**k
        stroke, dash = (t["axis"], "") if k == 0 else (t["grid"], ' stroke-dasharray="2 4"')
        body.append(f'<line x1="{left}" x2="{right}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{stroke}" stroke-width="1"{dash}/>')
        body.append(f'<text x="{left - 10}" y="{y(v) + 4:.1f}" font-size="12" text-anchor="end" fill="{t["muted"]}">{tick(k)}</text>')
    for s in sizes:
        body.append(f'<text x="{x(s):.1f}" y="{bottom + 22}" font-size="12" text-anchor="middle" fill="{t["muted"]}">{short_size(s)}</text>')
    body.append(f'<text x="{(left + right) / 2}" y="{bottom + 44}" font-size="12" text-anchor="middle" fill="{t["muted"]}">elements in the array</text>')
    ends = []
    for i, (case, pts) in enumerate(series.items()):
        color = t["series"][i]
        d = " ".join(f"{'M' if j == 0 else 'L'}{x(s):.1f} {y(v):.1f}" for j, (s, v) in enumerate(pts))
        body.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for s, v in pts:
            body.append(f'<circle cx="{x(s):.1f}" cy="{y(v):.1f}" r="4" fill="{color}" stroke="{t["surface"]}" stroke-width="2">'
                        f'<title>{escape(case)}, {s:,} elements: {times(v)}</title></circle>')
        ends.append([y(pts[-1][1]), case, pts[-1][1], color])
    ends.sort()  # spread the end labels so that none overlap
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 34)
    for ly, case, v, color in ends:
        body.append(f'<rect x="{right + 14}" y="{ly - 13:.1f}" width="10" height="10" rx="2" fill="{color}"/>')
        body.append(f'<text x="{right + 30}" y="{ly - 4:.1f}" font-size="13" font-family="{MONO}" fill="{t["text"]}">{escape(case)}</text>')
        body.append(f'<text x="{right + 30}" y="{ly + 12:.1f}" font-size="12" fill="{t["muted"]}">{times(v)} at {short_size(sizes[-1])}</text>')
    body.append(f'<text x="24" y="{H - 14}" font-size="11" fill="{t["muted"]}">{escape(footer(machine))}</text>')
    return svg(W, H, body, "Speedup of numers over NumPy by array size")


def bars_chart(results, t, machine):
    """The popular operations at one size, as bars from 1×: right is faster, left is slower."""
    data = {r["case"]: speedup(r) for r in results["results"] if r["size"] == args.size}
    differs = {m["case"] for m in results["mismatches"] if m["size"] == args.size}
    rows = [(label, data.get(case)) for case, label in POPULAR.items() if case in data or case in differs]
    rows.sort(key=lambda r: -(r[1] or 0))
    if not any(v for _, v in rows):
        raise SystemExit(f"no results at size {args.size:,}")
    W, row_h, left, right, top = 820, 26, 230, 760, 100
    H = top + row_h * len(rows) + 58
    lo, hi = log2_domain([v for _, v in rows if v])
    if math.log2(min(v for _, v in rows if v)) - lo < 0.5:  # room for the number left of the longest bar
        lo -= 1
    x = lambda v: left + (math.log2(v) - lo) / (hi - lo) * (right - left)
    bottom = top + row_h * len(rows)
    timed = [v for _, v in rows if v]
    slower = sum(v < 1 for v in timed)
    side = round(math.sqrt(args.size))
    body = heading(t, f"Speedup over NumPy, {args.size:,} float64 elements ({side}×{side} for matrices)",
                   f"The {len(rows)} most used operations. Median of repeated runs. {len(timed) - slower} faster, {slower} slower.", W)
    body.append(f'<text x="{x(1) - 8:.1f}" y="{top - 12}" font-size="12" text-anchor="end" fill="{t["muted"]}">← numers slower</text>')
    body.append(f'<text x="{x(1) + 8:.1f}" y="{top - 12}" font-size="12" fill="{t["muted"]}">numers faster →</text>')
    for k in range(lo, hi + 1):
        if k == 0:
            continue
        body.append(f'<line x1="{x(2.0**k):.1f}" x2="{x(2.0**k):.1f}" y1="{top - 4}" y2="{bottom}" stroke="{t["grid"]}" stroke-dasharray="2 4"/>')
        body.append(f'<text x="{x(2.0**k):.1f}" y="{bottom + 18}" font-size="12" text-anchor="middle" fill="{t["muted"]}">{tick(k)}</text>')
    body.append(f'<text x="{x(1):.1f}" y="{bottom + 18}" font-size="12" text-anchor="middle" fill="{t["muted"]}">1×</text>')
    for i, (case, v) in enumerate(rows):
        cy = top + i * row_h + row_h / 2
        h = row_h - 8
        x0, x1 = x(1), x(v)
        color = t["faster"] if v >= 1 else t["slower"]
        body.append(f'<text x="{left - 14}" y="{cy + 4:.1f}" font-size="13" font-family="{MONO}" text-anchor="end" fill="{t["text"]}">{escape(case)}</text>')
        if v is None:
            body.append(f'<text x="{x(1) + 8:.1f}" y="{cy + 4:.1f}" font-size="12" fill="{t["muted"]}">not timed: the result differs from NumPy\'s</text>')
            continue
        r = min(4, abs(x1 - x0))
        if v >= 1:  # rounded at the data end only, square at the 1× baseline
            d = f"M{x0:.1f} {cy - h / 2:.1f} H{x1 - r:.1f} Q{x1:.1f} {cy - h / 2:.1f} {x1:.1f} {cy - h / 2 + r:.1f} V{cy + h / 2 - r:.1f} Q{x1:.1f} {cy + h / 2:.1f} {x1 - r:.1f} {cy + h / 2:.1f} H{x0:.1f} Z"
            label = f'<text x="{x1 + 6:.1f}" y="{cy + 4:.1f}" font-size="12" fill="{t["text"]}">{times(v)}</text>'
        else:
            d = f"M{x0:.1f} {cy - h / 2:.1f} H{x1 + r:.1f} Q{x1:.1f} {cy - h / 2:.1f} {x1:.1f} {cy - h / 2 + r:.1f} V{cy + h / 2 - r:.1f} Q{x1:.1f} {cy + h / 2:.1f} {x1 + r:.1f} {cy + h / 2:.1f} H{x0:.1f} Z"
            label = f'<text x="{x1 - 6:.1f}" y="{cy + 4:.1f}" font-size="12" text-anchor="end" fill="{t["text"]}">{times(v)}</text>'
        body.append(f'<path d="{d}" fill="{color}"><title>{escape(case)}: {times(v)}</title></path>')
        body.append(label)
    body.append(f'<line x1="{x(1):.1f}" x2="{x(1):.1f}" y1="{top - 4}" y2="{bottom}" stroke="{t["axis"]}" stroke-width="1.5"/>')
    body.append(f'<text x="24" y="{H - 14}" font-size="11" fill="{t["muted"]}">{escape(footer(machine))}</text>')
    return svg(W, H, body, f"Speedup of numers over NumPy for the most used operations at {args.size:,} elements")


def table(rows, sizes, head):
    out = [f"| {head} | " + " | ".join(head_size(s, head) for s in sizes) + " |", "|---|" + "---:|" * len(sizes)]
    for case in dict.fromkeys(r["case"] for r in rows):
        cells = {r["size"]: speedup(r) for r in rows if r["case"] == case}
        out.append(f"| `{case}` | " + " | ".join(times(cells[s]) if s in cells else "" for s in sizes) + " |")
    return out


def head_size(s, head):
    return f"{round(math.sqrt(s))}×{round(math.sqrt(s))}" if head.endswith("matrix") else f"{s:,}"


def tables(results):
    m = results["machine"]
    out = ["# numers against NumPy", "",
           (f"Machine: {footer(m)}, {m['ram']} RAM, {m['os']}{', Rust ' + m['rustc'] if m.get('rustc') else ''}, numers installed with "
           f"`{m.get('build', 'maturin develop --release')}`."), ""]
    if results.get("runs"):
        scores = ", ".join(f"{r['geomean_speedup']:.3f}{' (kept)' if r['kept'] else ''}" for r in results["runs"])
        out += [(f"{len(results['runs'])} full runs, each in a fresh process; the one whose geometric-mean speedup is the "
                f"median was kept. Geometric means of all but the float128 group: {scores}."), ""]
    out += [("Each cell is NumPy's median time divided by numers' on the same data; above 1× numers is faster. "
            "Each result was checked against NumPy before it was timed. Inputs are float64 in [0.05, 0.95) "
            "unless the name says otherwise (`i` int64, `m` bool, `z` complex128, `s` and `t` strings of up to 8 digits, `A` a square matrix; `q`, `p`, `Q` and `P` in the float128 group are float128)."), ""]
    rows = results["results"]
    for group in dict.fromkeys(r["group"] for r in rows):
        g = [r for r in rows if r["group"] == group]
        mat = {r["case"] for r in g if r["size"] in (1_024, 99_856)}  # sizes of square matrices, side 32 and 316
        out += [f"## {group}", ""]
        flat = [r for r in g if r["case"] not in mat]
        if flat:
            out += table(flat, sorted({r["size"] for r in flat}), "elements") + [""]
        sq = [r for r in g if r["case"] in mat]
        if sq:
            out += table(sq, sorted({r["size"] for r in sq}), "square matrix") + [""]
    if results["mismatches"]:
        out += ["## Not timed: the result differs from NumPy's", "",
                "| case | sizes | how |", "|---|---|---|"]
        for case in dict.fromkeys(x["case"] for x in results["mismatches"]):
            ms = [x for x in results["mismatches"] if x["case"] == case]
            why = ms[0]["why"].replace("|", "\\|").replace("\n", " ")
            sizes = ", ".join(f"{x['size']:,}" for x in ms)
            out.append(f"| `{case}` | {sizes} | {why} |")
        out.append("")
    notes = results.get("notes") or {}
    if notes:
        out += ["## Notes", ""] + [f"- `{k}`: {v}." for k, v in notes.items()] + [""]
    if results.get("aliases"):
        out += ["## Aliases", "", "The same function under another name, timed once: " +
                ", ".join(f"`{k}` is `{v}`" for k, v in results["aliases"].items()) + ".", ""]
    if results.get("skipped"):
        out += ["## Not timed: nothing to time", ""]
        by = {}
        for name, why in results["skipped"].items():
            by.setdefault(why, []).append(name)
        out += [f"- {why[0].upper() + why[1:]}: " + ", ".join(f"`{n}`" for n in names) + "." for why, names in by.items()] + [""]
    return "\n".join(out)


def main():
    results = json.loads(pathlib.Path(args.results).read_text())
    assets = pathlib.Path(args.assets)
    assets.mkdir(parents=True, exist_ok=True)
    for mode, t in THEMES.items():
        (assets / f"bench-sizes-{mode}.svg").write_text(sizes_chart(results["results"], t, results["machine"]))
        (assets / f"bench-ops-{mode}.svg").write_text(bars_chart(results, t, results["machine"]))
    md = pathlib.Path(args.results).with_suffix(".md")
    md.write_text(tables(results))
    print(f"Wrote {assets}/bench-{{sizes,ops}}-{{light,dark}}.svg and {md}")


if __name__ == "__main__":
    main()
