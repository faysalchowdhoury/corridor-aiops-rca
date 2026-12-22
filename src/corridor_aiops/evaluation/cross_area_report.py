"""Summary table and macros for the joint-area and reverse-direction experiments (reads JSON only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

KEY = (("random_forest", "RF"), ("hist_gradient_boosting", "HGB"), ("tabular_transformer", "TT"))


def _auroc(block: dict, model: str) -> float:
    return block["models"][model]["mean_std_across_training_seeds"]["auroc"]["mean"]


def write_report(results_dir: Path, out_dir: Path) -> dict:
    h2 = json.loads((results_dir / "multi_attack_loao.json").read_text(encoding="utf-8"))["loao_k"]["folds"]
    u2 = json.loads((results_dir / "urban_transfer.json").read_text(encoding="utf-8"))["loao_urban"]
    configs = []  # (label, per-attack blocks, reference blocks, area key)
    attacks = sorted(a for a in h2 if h2[a]["status"] == "EVALUABLE")
    configs.append(("Highway 2 $\\to$ highway 2 (3 seeds)", {a: h2[a] for a in attacks}, None))
    configs.append(("Highway 2 $\\to$ urban 2 (3 seeds)", {a: u2[a] for a in attacks}, h2))
    for fname, area, label in (
        ("ca_u2_to_h2.json", "highway_2", "Urban 2 (1/16) $\\to$ highway 2 (1 seed)"),
        ("ca_joint_h2u2.json", "highway_2", "Both areas $\\to$ highway 2 (1 seed)"),
        ("ca_joint_h2u2.json", "urban_2", "Both areas $\\to$ urban 2 (1 seed)"),
    ):
        p = results_dir / fname
        if not p.exists():
            continue
        folds = json.loads(p.read_text(encoding="utf-8"))["folds"]
        blocks = {a: {"models": folds[a]["areas"][area]["models"]} for a in attacks
                  if folds[a]["status"] == "EVALUABLE" and "models" in folds[a]["areas"].get(area, {})}
        configs.append((label, blocks, h2 if area == "highway_2" else None))
    lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
             r"Training $\to$ test & \multicolumn{2}{c}{RF} & \multicolumn{2}{c}{HGB} & \multicolumn{2}{c}{TT} & Tree $<$0.6 & Rank $\rho$ \\",
             r"& med. & $\geq$0.9 & med. & $\geq$0.9 & med. & $\geq$0.9 & & \\", r"\midrule"]
    stats: dict = {}
    macros: dict[str, str] = {}
    tag = {0: "HH", 1: "HU", 2: "UH", 3: "JH", 4: "JU"}
    for i, (label, blocks, _ref) in enumerate(configs):
        ats = [a for a in attacks if a in blocks]
        row = [label]
        for m, w in KEY:
            v = np.array([_auroc(blocks[a], m) for a in ats])
            row += [f"{np.median(v):.3f}", str(int((v >= 0.9).sum()))]
            macros[f"CA{tag.get(i, i)}Median{w}"] = f"{np.median(v):.3f}"
            macros[f"CA{tag.get(i, i)}GeNinety{w}"] = str(int((v >= 0.9).sum()))
        tree = np.array([max(_auroc(blocks[a], "random_forest"), _auroc(blocks[a], "hist_gradient_boosting")) for a in ats])
        base = np.array([_auroc(h2[a], "random_forest") for a in ats])
        mine = np.array([_auroc(blocks[a], "random_forest") for a in ats])
        rho = "--" if i == 0 else f"{spearmanr(mine, base)[0]:.2f}"
        row += [str(int((tree < 0.6).sum())), rho]
        macros[f"CA{tag.get(i, i)}TreeLtSixty"] = str(int((tree < 0.6).sum()))
        macros[f"CA{tag.get(i, i)}Rho"] = rho
        macros[f"CA{tag.get(i, i)}N"] = str(len(ats))
        stats[label] = {k: v for k, v in macros.items() if k.startswith(f"CA{tag.get(i, i)}")}
        lines.append(" & ".join(row) + r" \\")
        if i == 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "results_crossarea.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "crossarea_macros.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    (results_dir / "cross_area_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return macros


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    print(json.dumps(write_report(args.results_dir, args.out_dir or args.results_dir), indent=1))


if __name__ == "__main__":
    main()
