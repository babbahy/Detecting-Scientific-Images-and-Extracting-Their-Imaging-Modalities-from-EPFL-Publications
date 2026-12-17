"""Draw the report's per-technique error figure from the saved test metrics.

  python report/make_figures.py   # reads metrics/finetuned/test.json and metrics/ablation/test.json,
                                  # writes report/figures/per_technique.tex

For every technique with at least 10 scientific test figures, and for the remaining techniques pooled, the figure
shows the missed technique labels (false negatives, left of zero) and the false technique labels (false positives,
right of zero) on the scientific test figures of three models: frozen SigLIP 2 with balanced weights, frozen with the
milder weights w_k (ablation.py) and fine-tuned. Counts come from the per_class entries of the technique reports;
the pooled row is checked against the totals.
The output is a TikZ picture, so the report needs no plotting library.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "metrics/finetuned/test.json"
ABLATION = ROOT / "metrics/ablation/test.json"
OUTPUT = ROOT / "report/figures/per_technique.tex"

MIN_FIGURES = 10                                   # techniques with fewer test figures are pooled into one row
SERIES = [("frozen", "Frozen", "257DE0"), ("frozen_mild_weights", "Frozen, $w_k$", "F47230"),
          ("fine_tuned", "Fine-tuned", "00B894")]
SHORT = {"scanning probe microscopy": "scanning probe", "magnetic resonance imaging": "MRI",
         "electron microscopy": "electron micr.", "fluorescence imaging": "fluorescence",
         "optical imaging": "optical", "gel / blot imaging": "gel / blot", "x-ray imaging": "X-ray"}
HALF_WIDTH, LIMIT, TICK = 2.75, 40, 10             # HALF_WIDTH centimetres hold LIMIT labels on each side of zero
BAR, GAP, GROUP_GAP = 0.13, 0.01, 0.14             # centimetres
LABEL_WIDTH = 2.3                                  # centimetres left of the plot for the technique names


def per_class(metrics, row):
    return metrics[row]["per_class"]


def error_rows(metrics):
    """[(label, {model: (missed, false)})] for the frequent techniques, then one row pooling the others."""
    support = {name: score["support"] for name, score in per_class(metrics, "frozen").items()}
    frequent = sorted((name for name in support if support[name] >= MIN_FIGURES), key=lambda name: -support[name])
    others = [name for name in support if support[name] < MIN_FIGURES]

    def counts(names):
        return {row: (sum(per_class(metrics, row)[name]["false_negatives"] for name in names),
                      sum(per_class(metrics, row)[name]["false_positives"] for name in names)) for row, _, _ in SERIES}

    rows = [(f"{SHORT.get(name, name)} ({support[name]})", counts([name])) for name in frequent]
    rows.append((f"{len(others)} others ({sum(support[name] for name in others)})", counts(others)))
    for row, _, _ in SERIES:
        report = metrics[row]
        assert sum(c[row][0] for _, c in rows) == report["false_negatives"]
        assert sum(c[row][1] for _, c in rows) == report["false_positives"]
    return rows


def picture(rows):
    scale = HALF_WIDTH / LIMIT
    group = len(SERIES) * (BAR + GAP) - GAP + GROUP_GAP
    height = len(rows) * group
    lines = [r"\begin{tikzpicture}[font=\scriptsize]"]
    lines += [rf"\definecolor{{series{i}}}{{HTML}}{{{colour}}}" for i, (_, _, colour) in enumerate(SERIES)]
    for count in range(-LIMIT, LIMIT + 1, TICK):
        x = count * scale
        lines.append(rf"\draw[{'black!60' if count == 0 else 'black!15'}] ({x:.3f},0) -- ({x:.3f},{height:.3f});")
        lines.append(rf"\node[below, black!70] at ({x:.3f},0) {{{abs(count)}}};")
    lines.append(rf"\node[below, black!70] at ({-HALF_WIDTH / 2:.3f},-0.28) {{$\leftarrow$ missed labels}};")
    lines.append(rf"\node[below, black!70] at ({HALF_WIDTH / 2:.3f},-0.28) {{false labels $\rightarrow$}};")
    for g, (label, counts) in enumerate(rows):
        top = height - g * group - GROUP_GAP / 2
        lines.append(rf"\node[left, text height=1.5ex, text depth=0.3ex] at ({-HALF_WIDTH - 0.05:.3f},"
                     rf"{top - (group - GROUP_GAP) / 2:.3f}) {{{label}}};")
        for i, (row, _, _) in enumerate(SERIES):
            y = top - i * (BAR + GAP)
            missed, false = counts[row]
            if missed:
                lines.append(rf"\fill[series{i}] ({-missed * scale:.3f},{y:.3f}) rectangle (0,{y - BAR:.3f});")
            if false:
                lines.append(rf"\fill[series{i}] (0,{y:.3f}) rectangle ({false * scale:.3f},{y - BAR:.3f});")
    lines.append(rf"\draw[black!40, densely dotted] ({-HALF_WIDTH - LABEL_WIDTH:.3f},{group:.3f})"   # above the pooled row
                 rf" -- ({HALF_WIDTH:.3f},{group:.3f});")
    x = -HALF_WIDTH - LABEL_WIDTH
    for i, (_, label, _) in enumerate(SERIES):
        lines.append(rf"\fill[series{i}] ({x:.2f},{height + 0.12:.3f}) rectangle ({x + 0.22:.2f},{height + 0.28:.3f});")
        lines.append(rf"\node[right, text height=1.5ex, text depth=0.3ex] at ({x + 0.22:.2f},{height + 0.20:.3f})"
                     rf" {{{label}}};")
        x += 0.75 + 0.14 * len(label)
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines) + "\n"


CORPUS = ROOT / "data/corpus/scores.parquet"
CORPUS_OUTPUT = ROOT / "report/figures/lab_technique.tex"
CONFIDENCE, STRICTNESS = 0.331, 0.6        # the dashboard model's cutoffs, chosen out of fold (fitted.joblib)
SHORTER = {**SHORT, "signal maps (spectrogram / eeg / seismic)": "signal maps", "spectroscopic imaging": "spectroscopic",
           "diffraction patterns": "diffraction", "infrared imaging": "infrared", "remote sensing": "remote sens.",
           "natural images": "natural", "depth imaging": "depth", "Unknown": "Unknown"}


def corpus_counts(scores):
    """Scientific images per (lab, technique) at the dashboard's default cutoffs; a paper of several labs counts for each."""
    import pandas as pd
    from categories.head import CATEGORIES, UNKNOWN
    from common import TECHNIQUE_COLUMNS
    images = scores[scores.p_scientific >= CONFIDENCE].copy()
    chosen = images[TECHNIQUE_COLUMNS].to_numpy() >= STRICTNESS
    images["technique"] = [[name for name, hit in zip(CATEGORIES, row) if hit] or [UNKNOWN] for row in chosen]
    images["lab"] = images.units.map(lambda units: sorted(set(units)))
    rows = images.explode("lab").explode("technique")
    table = pd.crosstab(rows.lab, rows.technique).reindex(columns=[*CATEGORIES, UNKNOWN], fill_value=0)
    table = table.loc[table.sum(axis=1).sort_values(ascending=False).index]
    summary = {"figures": len(scores), "papers": scores.paper_id.nunique(), "scientific": len(images),
               "papers_with_scientific": images.paper_id.nunique(),
               "unknown": int(images.technique.map(lambda t: t == [UNKNOWN]).sum())}
    return table, summary


def heatmap(table):
    """TikZ grid: one row per lab, one column per technique, shade growing with the square root of the count."""
    cell_w, cell_h, top = 0.78, 0.32, 0.0
    peak = max(1, table.to_numpy().max())
    lines = [r"\begin{tikzpicture}[font=\tiny]", r"\definecolor{ramp}{HTML}{257DE0}"]
    for j, technique in enumerate(table.columns):
        x = (j + 0.5) * cell_w
        lines.append(rf"\node[rotate=60, anchor=west] at ({x:.2f},{top + 0.08:.2f}) {{{SHORTER.get(technique, technique)}}};")
    for i, (lab, counts) in enumerate(table.iterrows()):
        y = top - (i + 1) * cell_h
        lines.append(rf"\node[anchor=east] at (-0.05,{y + cell_h / 2:.2f}) {{{lab}}};")
        for j, count in enumerate(counts):
            x = j * cell_w
            share = (count / peak) ** 0.5
            shade = int(round(8 + 92 * share)) if count else 0
            lines.append(rf"\fill[ramp!{shade}!white] ({x + 0.02:.2f},{y + 0.02:.2f}) rectangle "
                         rf"({x + cell_w - 0.02:.2f},{y + cell_h - 0.02:.2f});")
            if count:
                colour = "white" if share > 0.55 else "black!80"
                lines.append(rf"\node[{colour}] at ({x + cell_w / 2:.2f},{y + cell_h / 2:.2f}) {{{int(count)}}};")
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def corpus_figure(path, output):
    import sys
    import pandas as pd
    sys.path.insert(0, str(ROOT / "src"))
    if path.exists():
        scores = pd.read_parquet(path)
    else:   # scoring still running: use the finished chunks, a random sample of the corpus, with their metadata
        chunks = sorted((ROOT / "data/corpus/chunks").glob("chunk_*.parquet"))
        manifest = pd.read_parquet(ROOT / "data/corpus_manifest.parquet")
        scores = manifest[["figure_id", "paper_id", "units"]].merge(pd.concat(pd.read_parquet(c) for c in chunks), on="figure_id")
        print(f"partial: {len(scores)} figures from {len(chunks)} chunks")
    table, summary = corpus_counts(scores)
    output.write_text(heatmap(table))
    # Numbers quoted in the report text, as LaTeX macros, so the text follows the scores.
    numbers = {"corpusFigures": f"{summary['figures']:,}", "corpusPapers": f"{summary['papers']:,}",
               "corpusScientific": f"{summary['scientific']:,}",
               "corpusScientificShare": f"{100 * summary['scientific'] / summary['figures']:.0f}",
               "corpusPaperShare": f"{100 * summary['papers_with_scientific'] / summary['papers']:.0f}",
               "corpusUnknownShare": f"{100 * summary['unknown'] / max(1, summary['scientific']):.0f}",
               "corpusLabs": str(len(table))}
    output.with_name("corpus_numbers.tex").write_text(
        "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in numbers.items()))
    print(json.dumps(summary), output)


def main():
    parser = argparse.ArgumentParser(description="Draw the figures of the report.")
    parser.add_argument("--corpus", action="store_true", help="Draw the lab x technique map of the scored corpus instead")
    parser.add_argument("--metrics", type=Path, default=METRICS)
    parser.add_argument("--ablation", type=Path, default=ABLATION, help="ablation.py output with the w_k row")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.corpus:
        return corpus_figure(CORPUS, CORPUS_OUTPUT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored = json.loads(args.metrics.read_text())
    reports = {row: scored[row]["categories_on_known_positives"] for row in ("frozen", "fine_tuned")}
    reports["frozen_mild_weights"] = json.loads(args.ablation.read_text())["frozen_mild_weights"]
    args.output.write_text(picture(error_rows(reports)))
    print(args.output)


if __name__ == "__main__":
    main()
