"""Write the report's validation table (Appendix C) from the saved validation metrics.

  python report/validation_table.py   # reads metrics/baselines/val.json, metrics/finetuned/val.json,
                                      # metrics/ablation/val.json and checks.json; writes report/figures/validation_table.tex

The rows and columns are those of the test tables in Section IV (detection F1 and ROC AUC; technique micro-F1,
macro-F1, exact match, false labels and figures with no technique), so the two splits can be compared line by line.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "report/figures/validation_table.tex"

# (label, file, key); file is "baselines", "finetuned", "ablation" or "checks" (ablation.py --checks)
ROWS = [
    ("Majority", "baselines", "majority"),
    ("ResNet-50, frozen", "baselines", "resnet50"),
    ("DINOv2-base, frozen", "baselines", "dinov2"),
    ("SigLIP~2, frozen", "baselines", "siglip2"),
    ("\\quad with $C{=}0.003$", "checks", "siglip2_wider_c"),
    ("\\quad with cutoff 0.6", "checks", "balanced_tuned_cutoff"),
    ("\\quad with $w_k$", "ablation", "frozen_mild_weights"),
    ("BGE, caption only", "baselines", "bge"),
    ("SigLIP~2 frozen + BGE", "baselines", "siglip2+bge"),
    ("Fine-tuned $\\star$", "finetuned", "fine_tuned"),
    ("Fine-tuned + BGE $\\dagger$", "finetuned", "fine_tuned+bge"),
]


def number(value):
    return f"{value:.3f}"


def row_cells(sources, file, key):
    if file == "checks":     # one check changes only the detector, the other only the technique cutoff
        row = sources["checks"][key]["val"]
        if "roc_auc" in row:
            return [number(row["f1"]), number(row["roc_auc"])] + ["--"] * 5
        return ["--", "--", number(row["micro_f1"]), number(row["macro_f1"]), number(row["accuracy"]),
                str(row["false_positives"]), str(row["unknown"])]
    if file == "ablation":   # the w_k ablation changes only the technique head; detection is the frozen row's
        detection, techniques = None, sources["ablation"][key]
    else:
        detection = sources[file][key]["scientific"]
        techniques = sources[file][key]["categories_on_known_positives"]
    if detection is None:
        detection_cells = ["--", "--"]
    else:
        auc = detection.get("roc_auc")
        detection_cells = [number(detection["f1"]), number(auc) if auc is not None else "--"]
    return detection_cells + [number(techniques["micro_f1"]), number(techniques["macro_f1"]),
                              number(techniques["accuracy"]), str(techniques["false_positives"]),
                              str(techniques["unknown"])]


def table(sources):
    figures = sources["baselines"]["detection_data"]
    lines = [
        "\\begin{table}[htbp]",
        "  \\centering",
        f"  \\caption{{Validation scores ({figures['held_out_figures']} figures, {figures['held_out_scientific']} "
        "scientific), with the columns of Tables~\\ref{tab:detection} and~\\ref{tab:techniques}. Det.: detection. "
        "Ex.: exact match. FP: false labels. Unk.: figures with no technique. Fine-tuned: SigLIP~2 fine-tuned.}",
        "  \\label{tab:validation}",
        "  \\setlength{\\tabcolsep}{2.5pt}",
        "  \\begin{tabular}{lccccccc}",
        "    \\toprule",
        "    & \\multicolumn{2}{c}{Det.} & \\multicolumn{5}{c}{Techniques} \\\\",
        "    \\cmidrule(lr){2-3}\\cmidrule(lr){4-8}",
        "    Model & F1 & AUC & Micro & Macro & Ex. & FP & Unk. \\\\",
        "    \\midrule",
    ]
    for label, file, key in ROWS:
        if file == "finetuned" and key == "fine_tuned":
            lines.append("    \\midrule")
        lines.append(f"    {label} & " + " & ".join(row_cells(sources, file, key)) + " \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    sources = {name: json.loads((ROOT / "metrics" / folder / "val.json").read_text())
               for name, folder in [("baselines", "baselines"), ("finetuned", "finetuned"),
                                    ("ablation", "ablation")]}
    sources["checks"] = json.loads((ROOT / "metrics" / "ablation" / "checks.json").read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(table(sources))
    print(table(sources))


if __name__ == "__main__":
    main()
