"""LaTeX table, macros and figure for the multi-attack experiment (reads results JSON only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CATEGORY = {
    "constantPositionOffset": "Position",
    "randomPositionOffset": "Position",
    "positionMirroring": "Position",
    "constantSpeedOffset": "Speed",
    "randomSpeedOffset": "Speed",
    "zeroSpeedReport": "Speed",
    "suddenConstantSpeed": "Speed",
    "reversedHeading": "Heading",
    "feignedBraking": "Accel.",
    "accelerationMultiplication": "Accel.",
    "timeDelayAttack": "Timing",
    "dosAttack": "Multi",
    "trafficCongestionSybil": "Multi",
    "suddenStop": "Multi",
    "dataReplay": "Multi",
}
ORDER = [
    "constantPositionOffset", "randomPositionOffset", "positionMirroring",
    "constantSpeedOffset", "randomSpeedOffset", "zeroSpeedReport", "suddenConstantSpeed",
    "reversedHeading", "feignedBraking", "accelerationMultiplication", "timeDelayAttack",
    "dosAttack", "trafficCongestionSybil", "suddenStop", "dataReplay",
]
SHORT = {
    "constantPositionOffset": "ConstPos", "randomPositionOffset": "RandPos",
    "positionMirroring": "PosMirror", "constantSpeedOffset": "ConstSpd",
    "randomSpeedOffset": "RandSpd", "zeroSpeedReport": "ZeroSpd",
    "suddenConstantSpeed": "SudConstSpd", "reversedHeading": "RevHead",
    "feignedBraking": "FeignBrake", "accelerationMultiplication": "AccelMult",
    "timeDelayAttack": "TimeDelay", "dosAttack": "DoS",
    "trafficCongestionSybil": "Sybil", "suddenStop": "SudStop", "dataReplay": "Replay",
}
NAMES = {
    "isolation_forest": "IF", "one_class_svm": "OCSVM", "logistic_regression": "LR",
    "random_forest": "RF", "hist_gradient_boosting": "HGB", "supervised_mlp": "MLP",
    "tabular_transformer": "TT",
}


def _auroc(block: dict, model: str) -> float:
    return block["models"][model]["mean_std_across_training_seeds"]["auroc"]["mean"]


def write_report(results_dir: Path, paper_dir: Path, figures_dir: Path) -> dict:
    loao = json.loads((results_dir / "multi_attack_loao.json").read_text(encoding="utf-8"))
    matrix = json.loads((results_dir / "multi_attack_matrix.json").read_text(encoding="utf-8"))
    folds = loao["loao_k"]["folds"]
    models = loao["loao_k"]["models"]
    attacks = [a for a in ORDER if a in folds and folds[a]["status"] == "EVALUABLE"]
    sup = [m for m in ("logistic_regression", "random_forest", "hist_gradient_boosting",
                       "supervised_mlp", "tabular_transformer") if m in models]
    unsup = [m for m in ("isolation_forest", "one_class_svm") if m in models]

    # ---- table: per held-out attack AUROC (mean over seeds) ----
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
    (paper_dir.parent / "results" / "results_multiattack.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    # ---- summary statistics (all computed, written as macros) ----
    stats: dict[str, float | int] = {"NAttacks": len(attacks)}
    for m in sup + unsup:
        vals = np.array([_auroc(folds[a], m) for a in attacks])
        stats[f"{m}_median"] = float(np.median(vals))
        stats[f"{m}_min"] = float(vals.min())
        stats[f"{m}_below_half"] = int((vals < 0.5).sum())
        stats[f"{m}_ge_90"] = int((vals >= 0.9).sum())
    best_sup = np.array([max(_auroc(folds[a], m) for m in sup) for a in attacks])
    stats["best_sup_below_half"] = int((best_sup < 0.5).sum())
    stats["best_sup_lt_70"] = int((best_sup < 0.7).sum())
    stats["best_sup_ge_90"] = int((best_sup >= 0.9).sum())
    # ---- matrix statistics and macros ----
    mats = matrix["pairwise_matrix"]["auroc"]
    for m, rows in mats.items():
        diag = [rows[a][a] for a in attacks if rows.get(a, {}).get(a) is not None]
        off = [v for a in rows for b, v in rows[a].items() if b != a and v is not None]
        stats[f"matrix_{m}_diag_median"] = float(np.median(diag))
        stats[f"matrix_{m}_off_median"] = float(np.median(off))
        stats[f"matrix_{m}_off_ge90"] = float(np.mean(np.array(off) >= 0.9))
        stats[f"matrix_{m}_off_lt50"] = float(np.mean(np.array(off) < 0.5))
        stats[f"matrix_{m}_diag_lt70"] = int(sum(v < 0.7 for v in diag))
    tree_best = [max(_auroc(folds[a], "random_forest"), _auroc(folds[a], "hist_gradient_boosting")) for a in attacks]
    tt = [_auroc(folds[a], "tabular_transformer") for a in attacks]
    stats["tree_ge_tt"] = int(sum(t >= u for t, u in zip(tree_best, tt)))
    by_cat = {}
    for a, v in zip(attacks, best_sup):
        by_cat.setdefault(CATEGORY[a], []).append(v)
    for c, v in by_cat.items():
        stats[f"cat_{c}_mean_best"] = float(np.mean(v))
    stats["dropped_total"] = int(sum(loao["dropped_conflicting_label_broadcasts"].values()))
    stats["dropped_archives"] = int(sum(1 for v in loao["dropped_conflicting_label_broadcasts"].values() if v))
    stats["test_senders_median"] = int(np.median([folds[a]["test_senders"] for a in attacks]))
    stats["train_records_median"] = int(np.median([folds[a]["records"]["train"] for a in attacks]))
    (results_dir / "multi_attack_summary.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    word = {"logistic_regression": "LR", "random_forest": "RF", "hist_gradient_boosting": "HGB",
            "supervised_mlp": "MLP", "tabular_transformer": "TT", "isolation_forest": "IF", "one_class_svm": "OCSVM"}
    def f3(x): return f"{x:.3f}"
    macros = {"MANAttacks": str(stats["NAttacks"]), "MADropped": f"{stats['dropped_total']:,}", "MADroppedArchives": str(stats["dropped_archives"]),
              "MABestSupGeNinety": str(stats["best_sup_ge_90"]), "MABestSupLtSeventy": str(stats["best_sup_lt_70"]),
              "MABestSupLtHalf": str(stats["best_sup_below_half"]), "MATreeGeTT": str(stats["tree_ge_tt"]),
              "MATestSenders": str(stats["test_senders_median"]), "MATrainRecords": f"{stats['train_records_median']:,}"}
    for m, w in word.items():
        if m in models:
            macros[f"MAMedian{w}"] = f3(stats[f"{m}_median"])
            macros[f"MABelowHalf{w}"] = str(stats[f"{m}_below_half"])
            macros[f"MAGeNinety{w}"] = str(stats[f"{m}_ge_90"])
    for m, w in (("random_forest", "RF"), ("hist_gradient_boosting", "HGB"), ("logistic_regression", "LR")):
        macros[f"MAMatDiag{w}"] = f3(stats[f"matrix_{m}_diag_median"])
        macros[f"MAMatOff{w}"] = f3(stats[f"matrix_{m}_off_median"])
        macros[f"MAMatOffGeNinety{w}"] = f"{100 * stats[f'matrix_{m}_off_ge90']:.0f}"
        macros[f"MAMatOffLtHalf{w}"] = f"{100 * stats[f'matrix_{m}_off_lt50']:.0f}"
        macros[f"MAMatDiagLtSeventy{w}"] = str(stats[f"matrix_{m}_diag_lt70"])
    cat_key = {"Position": "Pos", "Speed": "Spd", "Heading": "Head", "Accel.": "Acc", "Timing": "Time", "Multi": "Multi"}
    for c, k in cat_key.items():
        if f"cat_{c}_mean_best" in stats:
            macros[f"MACat{k}"] = f3(stats[f"cat_{c}_mean_best"])
    text = "% Generated by multiattack_report.py from results/multi_attack_*.json\n"
    text += "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
    (paper_dir.parent / "results" / "multi_attack_macros.tex").write_text(text, encoding="utf-8")

    # ---- figure: pairwise transfer matrix (RF) + LOAO bars ----
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman"], "pdf.fonttype": 42})

    mm = matrix["pairwise_matrix"]["auroc"]["random_forest"]
    grid = np.full((len(attacks), len(attacks)), np.nan)
    for i, tr in enumerate(attacks):
        for j, te in enumerate(attacks):
            v = mm.get(tr, {}).get(te)
            if v is not None:
                grid[i, j] = v
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 10.6), gridspec_kw={"height_ratios": [1.25, 1]})
    im = ax[0].pcolormesh(np.arange(len(attacks) + 1) - 0.5, np.arange(len(attacks) + 1) - 0.5,
                         np.ma.masked_invalid(grid), vmin=0.0, vmax=1.0, cmap="RdBu")
    ax[0].set_xlim(-0.5, len(attacks) - 0.5)
    ax[0].set_ylim(len(attacks) - 0.5, -0.5)
    ax[0].set_aspect("equal")
    ax[0].set_xticks(range(len(attacks)), [SHORT[a] for a in attacks], rotation=60, ha="right", fontsize=9)
    ax[0].set_yticks(range(len(attacks)), [SHORT[a] for a in attacks], fontsize=9)
    ax[0].set_xlabel("Test attack (category)")
    ax[0].set_ylabel("Training attack (single category)")
    ax[0].set_title("(a) Random forest AUROC, train on one attack", fontsize=11)
    for i in range(len(attacks)):
        for j in range(len(attacks)):
            if not np.isnan(grid[i, j]):
                ax[0].text(j, i, f"{grid[i, j]*100:.0f}", ha="center", va="center", fontsize=7,
                           color="white" if grid[i, j] < 0.2 or grid[i, j] > 0.85 else "black")
    cb = fig.colorbar(im, ax=ax[0], fraction=0.023, pad=0.02, aspect=40)
    cb.set_label("AUROC (0.5 = chance)")
    y = np.arange(len(attacks))
    show = [m for m in ("random_forest", "hist_gradient_boosting", "tabular_transformer", "one_class_svm") if m in models]
    height = 0.8 / len(show)
    colors = {"random_forest": "#1f6fb2", "hist_gradient_boosting": "#2ca02c",
              "tabular_transformer": "#9467bd", "one_class_svm": "#d62728"}
    for k, m in enumerate(show):
        ax[1].barh(y + k * height, [_auroc(folds[a], m) for a in attacks], height,
                   label=NAMES[m], color=colors[m])
    ax[1].axvline(0.5, color="black", lw=0.8, ls="--")
    ax[1].set_yticks(y + height * (len(show) - 1) / 2, [SHORT[a] for a in attacks], fontsize=9)
    ax[1].invert_yaxis()
    ax[1].set_xlim(0, 1)
    ax[1].set_xlabel("AUROC on the held-out attack (0 to 1)")
    ax[1].set_title("(b) Leave-one-attack-out, trained on the other 14", fontsize=11)
    ax[1].legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=len(show), frameon=False)
    fig.tight_layout()
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figures_dir / "fig6_multi_attack.pdf")
    fig.savefig(figures_dir / "fig6_multi_attack.png", dpi=300)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--paper-dir", type=Path, required=True)
    args = parser.parse_args()
    stats = write_report(args.results_dir, args.paper_dir, args.paper_dir / "figures")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
