"""LaTeX table and macros for the highway-to-urban transfer experiment (reads results JSON only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from corridor_aiops.evaluation.multiattack_report import CATEGORY, NAMES, ORDER, SHORT

WORD = {"logistic_regression": "LR", "random_forest": "RF", "hist_gradient_boosting": "HGB",
        "supervised_mlp": "MLP", "tabular_transformer": "TT", "isolation_forest": "IF",
        "one_class_svm": "OCSVM"}


def _auroc(block: dict, model: str) -> float:
    return block["models"][model]["mean_std_across_training_seeds"]["auroc"]["mean"]


def write_report(results_dir: Path, out_dir: Path) -> dict:
    urban = json.loads((results_dir / "urban_transfer.json").read_text(encoding="utf-8"))
    highway = json.loads((results_dir / "multi_attack_loao.json").read_text(encoding="utf-8"))
    folds = urban["loao_urban"]
    hfolds = highway["loao_k"]["folds"]
    models = urban["models"]
    attacks = [a for a in ORDER if a in folds and folds[a]["status"] == "EVALUABLE"]

    lines = [
        r"\begin{tabular}{llr" + "r" * len(models) + "}",
        r"\toprule",
        "Held-out attack & Class & Att. & " + " & ".join(NAMES[m] for m in models) + r" \\",
        r"\midrule",
    ]
    for a in attacks:
        b = folds[a]
        row = [SHORT[a], CATEGORY[a], f"{b['test_attackers']:,}"]
        best = max(_auroc(b, m) for m in models)
        for m in models:
            v = _auroc(b, m)
            cell = f"{v:.3f}"
            if v < 0.5:
                cell = r"\textit{" + cell + "}"
            if abs(v - best) < 1e-12:
                cell = r"\textbf{" + cell + "}"
            row.append(cell)
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "results_urban2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    stats: dict[str, float | int] = {"NAttacks": len(attacks)}
    for m in models:
        u = np.array([_auroc(folds[a], m) for a in attacks])
        h = np.array([_auroc(hfolds[a], m) for a in attacks])
        stats[f"{m}_median"] = float(np.median(u))
        stats[f"{m}_ge_90"] = int((u >= 0.9).sum())
        stats[f"{m}_lt_60"] = int((u < 0.6).sum())
        stats[f"{m}_highway_median"] = float(np.median(h))
        stats[f"{m}_spearman"] = float(spearmanr(u, h)[0])
    tree = np.array([max(_auroc(folds[a], "random_forest"), _auroc(folds[a], "hist_gradient_boosting"))
                     for a in attacks])
    htree = np.array([max(_auroc(hfolds[a], "random_forest"), _auroc(hfolds[a], "hist_gradient_boosting"))
                      for a in attacks])
    stats["tree_best_lt_60"] = int((tree < 0.6).sum())
    stats["tree_best_ge_90"] = int((tree >= 0.9).sum())
    stats["highway_tree_best_lt_60"] = int((htree < 0.6).sum())
    stats["both_areas_lt_60"] = int(((tree < 0.6) & (htree < 0.6)).sum())
    stats["messages_median"] = int(np.median(list(urban["messages_per_archive"]["urban_2"].values()))
                                   if isinstance(urban["messages_per_archive"].get("urban_2"), dict)
                                   else np.median(list(urban["messages_per_archive"].values())))
    stats["test_senders_median"] = int(np.median([folds[a]["test_senders"] for a in attacks]))
    stats["train_records_median"] = int(np.median([folds[a]["records"]["train"] for a in attacks]))
    (results_dir / "urban_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    def f3(x: float) -> str:
        return f"{x:.3f}"

    macros = {"UTNAttacks": str(stats["NAttacks"]), "UTTreeLtSixty": str(stats["tree_best_lt_60"]),
              "UTTreeGeNinety": str(stats["tree_best_ge_90"]),
              "UTHighwayTreeLtSixty": str(stats["highway_tree_best_lt_60"]),
              "UTBothLtSixty": str(stats["both_areas_lt_60"]),
              "UTMessages": f"{stats['messages_median']:,}", "UTTestSenders": f"{stats['test_senders_median']:,}",
              "UTTrainRecords": f"{stats['train_records_median']:,}"}
    for m, w in WORD.items():
        if m in models:
            macros[f"UTMedian{w}"] = f3(stats[f"{m}_median"])
            macros[f"UTGeNinety{w}"] = str(stats[f"{m}_ge_90"])
            macros[f"UTLtSixty{w}"] = str(stats[f"{m}_lt_60"])
            macros[f"UTHighwayMedian{w}"] = f3(stats[f"{m}_highway_median"])
            macros[f"UTSpearman{w}"] = f"{stats[f'{m}_spearman']:.2f}"
    text = "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (out_dir / "urban_macros.tex").write_text(text, encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    stats = write_report(args.results_dir, args.out_dir or args.results_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
