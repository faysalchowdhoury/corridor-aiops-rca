"""Cross-area leave-one-attack-out: highway 2 fits, urban 2 tests, every published attack.

The multi-attack leave-one-attack-out (LOAO-K) tests transfer to an unseen attack inside one
area. This module adds the area dimension. For every attack category ``a`` the detectors are
fit, normalized, checkpoint-selected and thresholded on the official train and validation
splits of *all other* InTAS highway 2 attack archives. They are then scored, unchanged, on the
official test split of the InTAS urban 2 archive of ``a``. Nothing from urban 2 enters fitting,
tuning, normalization or threshold selection, and the area is geographically different, so no
sender, message or composite cluster is shared (composite clusters embed the scenario name).

Only the official test split of each urban archive is parsed. Windows never cross a
``corridor_id`` and every ``corridor_id`` embeds its split, so test-only parsing yields the same
windows as parsing the whole archive. Nothing is simulated.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

from corridor_aiops.data.parse import veremi_archive_identity, veremi_events
from corridor_aiops.evaluation.benchmark import (
    FULL_CONFIG,
    SEED_BASE,
    _log,
    build_event_table,
    run_models,
    split_eligibility,
    summarize_seeds,
)
from corridor_aiops.evaluation.multiattack import (
    BOOTSTRAP_SEED,
    DEFAULT_MODELS,
    cluster_auroc_interval,
)

SOURCE_AREA = "InTAS_highway_2_"
TARGET_AREA = "InTAS_urban_2_"


def load_both_areas(highway_dir: Path, urban_dir: Path):
    """Highway 2 (all splits) plus urban 2 (official test split only) in one event table."""
    events: list = []
    archive_of_event: list[str] = []
    counts: dict[str, dict[str, int]] = {"highway_2": {}, "urban_2": {}}
    dropped: dict[str, dict[str, int]] = {"highway_2": {}, "urban_2": {}}
    for area, directory, pattern, splits in (
        ("highway_2", highway_dir, "InTAS_highway_2_*.zip", None),
        ("urban_2", urban_dir, "InTAS_urban_2_*.zip", ("test",)),
    ):
        for archive in sorted(Path(directory).glob(pattern)):
            _, category = veremi_archive_identity(archive)
            log: dict[str, int] = {}
            parsed = list(veremi_events(archive, splits=splits, conflicts="drop", conflict_log=log))
            counts[area][category] = len(parsed)
            dropped[area][category] = log["dropped_broadcasts"]
            events.extend(parsed)
            archive_of_event.extend([category] * len(parsed))
            _log(f"parsed {archive.name}: {len(parsed)} messages")
    return build_event_table(events, archive_of_event), counts, dropped


def run_urban_loao(table, attacks, models, seeds, epochs, samples):
    in_source = np.char.startswith(table.corridor.astype(str), SOURCE_AREA)
    in_target = np.char.startswith(table.corridor.astype(str), TARGET_AREA)
    folds: dict[str, Any] = {}
    for held in attacks:
        others = [a for a in attacks if a != held]
        fit = in_source & np.isin(table.archive, others)
        split_rows = {
            "train": np.flatnonzero(fit & (table.split == "train")),
            "validation": np.flatnonzero(fit & (table.split == "validation")),
            "test": np.flatnonzero(in_target & (table.archive == held) & (table.split == "test")),
        }
        reason = split_eligibility(table.labels, split_rows)
        if reason is not None:
            folds[held] = {"status": "NOT_EVALUABLE", "reason": reason}
            _log(f"urban LOAO {held}: not evaluable ({reason})")
            continue
        summaries, raw, _ = run_models(
            table, split_rows, models, config=FULL_CONFIG, seeds=seeds, epochs=epochs,
            label=f"urban LOAO hold out {held}",
        )
        test = split_rows["test"]
        test_labels = table.labels[test]
        clusters = np.asarray(
            [f"{c}|{s}" for c, s in zip(table.corridor[test], table.source[test], strict=True)]
        )
        block: dict[str, Any] = {
            "status": "EVALUABLE",
            "records": {k: int(len(v)) for k, v in split_rows.items()},
            "test_attackers": int(test_labels.sum()),
            "test_senders": int(len(set(table.source[test].tolist()))),
            "train_attack_types": len(others),
            "models": {},
        }
        for name in models:
            per_seed = []
            for index, run in enumerate(raw[name]):
                metrics = summaries[name]["per_seed"][index]
                per_seed.append(
                    {
                        "auroc": float(roc_auc_score(test_labels, run["test_scores"])),
                        "f1_cyber_vs_benign": metrics["f1_cyber_vs_benign"],
                        "validation_calibrated_recall_at_far_1.0pct": metrics[
                            "validation_calibrated_recall_at_far_1.0pct"
                        ],
                        "validation_calibrated_realized_far_at_far_1.0pct": metrics[
                            "validation_calibrated_realized_far_at_far_1.0pct"
                        ],
                    }
                )
            first_scores = raw[name][0]["test_scores"]
            block["models"][name] = {
                "per_seed": per_seed,
                "mean_std_across_training_seeds": summarize_seeds(per_seed),
                "first_seed_cluster_bootstrap_auroc_95ci": cluster_auroc_interval(
                    test_labels, first_scores, clusters, samples=samples, seed=BOOTSTRAP_SEED
                ),
            }
        folds[held] = block
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--highway-dir", type=Path, required=True)
    parser.add_argument("--urban-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--attacks", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--train-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--out", default="urban_transfer.json")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    torch.use_deterministic_algorithms(True)
    table, counts, dropped = load_both_areas(args.highway_dir, args.urban_dir)
    attacks = sorted(set(counts["highway_2"]) & set(counts["urban_2"]))
    if args.attacks:
        attacks = [a for a in attacks if a in args.attacks]
    seeds = [SEED_BASE + i for i in range(args.train_seeds)]
    result: dict[str, Any] = {
        "dataset": "VeReMi NextGen InTAS: fit on highway 2, test on urban 2, every shared attack",
        "attacks": attacks,
        "messages_per_archive": counts,
        "dropped_conflicting_label_broadcasts": dropped,
        "protocol": {
            "training_seeds": seeds,
            "epochs": args.epochs,
            "bootstrap_samples": args.bootstrap_samples,
            "rule": (
                "fit/validation: other attacks, official train/validation of highway 2, all "
                "senders; test: held-out attack, official test split of urban 2"
            ),
        },
        "loao_urban": run_urban_loao(
            table, attacks, args.models, seeds, args.epochs, args.bootstrap_samples
        ),
        "models": list(args.models),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / args.out).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _log(f"wrote {args.results_dir / args.out}")


if __name__ == "__main__":
    main()
