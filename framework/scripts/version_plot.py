"""Line chart of the score of every kept instruction version against the training step, one line per dataset.

Usage: python3 scripts/version_plot.py <results folder of one model> [run name] [--out <file.svg>]
  e.g. python3 scripts/version_plot.py results/example evore

Writes an SVG (no plotting library needed) with two panels: test set on top, validation set below.
A point is a version that was kept (v0 sits at step 0); the pale tail runs to the last training step,
during which nothing more was kept. Scores come from the same files as scripts/version_table.py.
"""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

# name, label, colour (fixed order: the colour belongs to the dataset)
DATASETS = [("gutbrainie", "GutBrainIE", "#257de0"), ("midred", "MiDRED", "#f47230"),
            ("microbiorel", "MicrobioRel", "#00b894"), ("recode", "RECoDe", "#f2a600"),
            ("biored", "BioRED", "#ee7fac"), ("dimbre", "DiMB-RE", "#008a17")]
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
FONT = "Arial,'Liberation Sans',sans-serif"
WIDTH, LEFT, RIGHT = 820, 58, 26
PLOT_H, Y_MIN, Y_MAX = 300, 0.30, 0.90


def load(root: Path, name: str) -> list[dict]:
    series = []
    for dataset, label, colour in DATASETS:
        folder = root / dataset / name
        if not (folder / "instruction.json").is_file():
            continue
        versions = json.loads((folder / "instruction.json").read_text(encoding="utf-8"))["versions"]
        steps = sum(1 for line in open(folder / "log.jsonl", encoding="utf-8") if line.strip())
        points = []
        for v in versions:
            metrics = folder / f"eval_test_v{v['version']}" / "metrics.json"
            test = json.loads(metrics.read_text(encoding="utf-8"))["score"] if metrics.is_file() else None
            points.append({"version": v["version"], "step": v["step"], "valid": v["valid"]["score"], "test": test})
        series.append({"label": label, "colour": colour, "steps": steps, "points": points})
    return series


def panel(series: list[dict], key: str, title: str, top: float, max_step: int) -> tuple[str, float]:
    """One panel starting at height `top`; returns its SVG and the height where it ends."""
    plot_w = WIDTH - LEFT - RIGHT
    out = [f'<text x="{LEFT}" y="{top + 16}" font-size="15" font-weight="600" fill="{INK}">{title}</text>']
    # legend: three columns, each entry "line key + name + first score -> last score"
    legend_top, column = top + 40, plot_w / 3
    for i, s in enumerate(series):
        x, y = LEFT + (i % 3) * column, legend_top + (i // 3) * 20
        scores = [p[key] for p in s["points"] if p[key] is not None]
        out.append(f'<line x1="{x:.1f}" y1="{y - 4}" x2="{x + 18:.1f}" y2="{y - 4}" stroke="{s["colour"]}" stroke-width="2" stroke-linecap="round"/>'
                   f'<circle cx="{x + 9:.1f}" cy="{y - 4}" r="3.5" fill="{s["colour"]}"/>'
                   f'<text x="{x + 26:.1f}" y="{y}" font-size="12.5" fill="{INK}">{s["label"]}'
                   f'<tspan fill="{MUTED}" dx="8">{scores[0]:.3f} → {scores[-1]:.3f}</tspan></text>')
    plot_top = legend_top + 20 * ((len(series) + 2) // 3) + 12
    bottom = plot_top + PLOT_H

    def px(step: float) -> float:
        return LEFT + plot_w * step / max_step

    def py(score: float) -> float:
        return bottom - PLOT_H * (score - Y_MIN) / (Y_MAX - Y_MIN)

    for tick in range(int(Y_MIN * 10), int(Y_MAX * 10) + 1):
        y = py(tick / 10)
        out.append(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{WIDTH - RIGHT}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>'
                   f'<text x="{LEFT - 8}" y="{y + 4:.1f}" font-size="11.5" fill="{MUTED}" text-anchor="end">{tick / 10:.1f}</text>')
    for step in range(0, max_step + 1, 4):
        out.append(f'<text x="{px(step):.1f}" y="{bottom + 17}" font-size="11.5" fill="{MUTED}" text-anchor="middle">{step}</text>')
    out.append(f'<text x="{LEFT + plot_w / 2:.1f}" y="{bottom + 37}" font-size="12" fill="{MUTED}" text-anchor="middle">Training step (one batch per step)</text>')
    out.append(f'<text x="{LEFT - 44}" y="{plot_top - 14}" font-size="12" fill="{MUTED}">micro-F1</text>')

    marks, labels = [], []
    for s in series:
        points = [p for p in s["points"] if p[key] is not None]
        path = " ".join(f'{"M" if i == 0 else "L"}{px(p["step"]):.1f},{py(p[key]):.1f}' for i, p in enumerate(points))
        last = points[-1]
        if s["steps"] > last["step"]:            # nothing kept after the last version: pale tail to the end of training
            out.append(f'<line x1="{px(last["step"]):.1f}" y1="{py(last[key]):.1f}" x2="{px(s["steps"]):.1f}" y2="{py(last[key]):.1f}" '
                       f'stroke="{s["colour"]}" stroke-width="2" stroke-linecap="round" opacity="0.38"/>'
                       f'<line x1="{px(s["steps"]):.1f}" y1="{py(last[key]) - 4:.1f}" x2="{px(s["steps"]):.1f}" y2="{py(last[key]) + 4:.1f}" '
                       f'stroke="{s["colour"]}" stroke-width="2" stroke-linecap="round" opacity="0.38"/>')
        out.append(f'<path d="{path}" fill="none" stroke="{s["colour"]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>')
        for p in points:
            marks.append(f'<circle cx="{px(p["step"]):.1f}" cy="{py(p[key]):.1f}" r="4" fill="{s["colour"]}" stroke="{SURFACE}" stroke-width="1.5">'
                         f'<title>{s["label"]} v{p["version"]} at step {p["step"]} ({p[key]:.3f})</title></circle>')
        best = max(points, key=lambda p: p[key])
        if best[key] - last[key] >= 0.03:        # an earlier version clearly above the final one: name it
            labels.append(f'<text x="{px(best["step"]):.1f}" y="{py(best[key]) - 9:.1f}" font-size="11.5" fill="{INK}" text-anchor="middle" '
                          f'stroke="{SURFACE}" stroke-width="3" paint-order="stroke">v{best["version"]} {best[key]:.3f}</text>')
    return "\n".join(out + marks + labels), bottom + 48


def main() -> int:
    args = sys.argv[1:]
    out_file = None
    if "--out" in args:
        at = args.index("--out")
        out_file = Path(args[at + 1])
        del args[at:at + 2]
    root, name = Path(args[0]), (args[1] if len(args) > 1 else "evore")
    series = load(root, name)
    max_step = max(4 * -(-s["steps"] // 4) for s in series)
    out_file = out_file or root / f"version_curve_{name}.svg"
    top, body = 44.0, []
    for key, title in (("test", "Test set"), ("valid", "Validation set (used for selection, so scores may be optimistic)")):
        text, top = panel(series, key, title, top, max_step)
        body.append(text)
        top += 14
    notes = [
        f"Model {root.name}  |  Run {name}",
        "Dots mark the initial and accepted versions. Pale lines extend the last recorded score to the end of training.",
        "MicrobioRel and RECoDe assign one label per pair. Micro-F1 equals accuracy when every pair has a prediction.",
    ]
    height = top + 18 * len(notes) + 8
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height:.0f}" width="{WIDTH}" height="{height:.0f}" font-family="{FONT}">\n'
           f'<rect width="{WIDTH}" height="{height:.0f}" fill="{SURFACE}"/>\n'
           f'<text x="{LEFT}" y="26" font-size="17" font-weight="600" fill="{INK}">Instruction scores across training steps</text>\n'
           + "\n".join(body) +
           "".join(f'\n<text x="{LEFT}" y="{top + 6 + 18 * i:.0f}" font-size="11.5" fill="{MUTED}">{escape(line)}</text>' for i, line in enumerate(notes))
           + "\n</svg>\n")
    out_file.write_text(svg, encoding="utf-8")
    print("wrote", out_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
