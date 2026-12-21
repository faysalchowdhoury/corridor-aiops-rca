"""Multi-attack generalization on InTAS highway 2 (all attack archives of the release).

Two experiments extend the two-attack LOAO of the main benchmark without touching it:

* **Leave-one-attack-out (LOAO-K).** For every attack category ``a`` the detectors are fit,
  normalized, checkpoint-selected and thresholded on the official train and validation
  splits of *all other* attack archives, and tested on the official test split of ``a``.
  Bare ``source_id`` values are split into two halves by a salted SHA-256 order within
  attacker-ever and never-attacker strata. Only the source half may appear in fitting data
  and only the target half in test data, so no sender and (because composite clusters embed
  the archive) no message is shared. This is the protocol of the two-attack sender-disjoint
  deduplicated LOAO, applied to K attack categories.
* **Pairwise transfer matrix.** A fast detector is trained on one attack's source-half
  train/validation splits and scored on every attack's target-half test split.

All numbers are computed from the official archives; nothing is simulated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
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

SALT = "corridor-aiops-multi-attack-v1"
BOOTSTRAP_SEED = 20261220
DEFAULT_MODELS = (
    "isolation_forest",
    "one_class_svm",
    "logistic_regression",
    "random_forest",
    "hist_gradient_boosting",
    "supervised_mlp",
    "tabular_transformer",
)
MATRIX_MODELS = ("logistic_regression", "random_forest", "hist_gradient_boosting")


def load_attack_table(data_dir: Path, attacks: list[str] | None = None):
    """Parse every ``InTAS_highway_2_<attack>.zip`` into one causal-window table."""
    events: list = []
    archive_of_event: list[str] = []
    counts: dict[str, int] = {}
    dropped: dict[str, int] = {}
    for archive in sorted(Path(data_dir).glob("InTAS_highway_2_*.zip")):
        _, category = veremi_archive_identity(archive)
        if attacks and category not in attacks:
            continue
        started = time.time()
        log: dict[str, int] = {}
        parsed = list(veremi_events(archive, conflicts="drop", conflict_log=log))
        dropped[category] = log["dropped_broadcasts"]
        counts[category] = len(parsed)
        events.extend(parsed)
        archive_of_event.extend([category] * len(parsed))
        _log(f"parsed {archive.name}: {len(parsed)} messages in {time.time() - started:.0f}s")
    if len(counts) < 3:
        raise FileNotFoundError(f"Need at least three attack archives in {data_dir}")
    return build_event_table(events, archive_of_event), counts, dropped


def sender_halves(table, *, swap: bool = False) -> tuple[set[str], set[str]]:
    """(source, target) bare sender halves, stratified by attacker-ever status."""
    attacker_ids = set(table.source[table.labels == 1].tolist())
    ids = sorted(set(table.source.tolist()))
    halves: tuple[set[str], set[str]] = (set(), set())
    for stratum in ([s for s in ids if s in attacker_ids], [s for s in ids if s not in attacker_ids]):
        ordered = sorted(
            stratum, key=lambda s: hashlib.sha256(f"{SALT}:{s}".encode()).hexdigest()
        )
        cut = len(ordered) // 2
        halves[0].update(ordered[:cut])
        halves[1].update(ordered[cut:])
    return (halves[1], halves[0]) if swap else halves


def _rows(table, *, attacks, splits, senders) -> np.ndarray:
    mask = np.isin(table.archive, list(attacks)) & np.isin(table.split, list(splits))
    mask &= np.isin(table.source, list(senders))
    return np.flatnonzero(mask)


def cluster_auroc_interval(labels, scores, clusters, *, samples: int, seed: int):
    """Percentile 95% interval of AUROC under a sender-cluster bootstrap."""
    codes, inverse = np.unique(clusters, return_inverse=True)
    members = [[] for _ in codes]
    for row, code in enumerate(inverse):
        members[code].append(row)
    members = [np.asarray(m, dtype=np.int64) for m in members]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(samples):
        picked = rng.integers(0, len(members), size=len(members))
        rows = np.concatenate([members[i] for i in picked])
        sample_labels = labels[rows]
        if sample_labels.min() == sample_labels.max():
            continue
        draws.append(roc_auc_score(sample_labels, scores[rows]))
    if not draws:
        return None
    low, high = np.percentile(draws, [2.5, 97.5])
    return [float(low), float(high), len(draws)]


def run_loao_k(table, attacks, models, seeds, epochs, samples, swap):
    source, target = sender_halves(table, swap=swap)
    folds: dict[str, Any] = {}
    for held in attacks:
        others = [a for a in attacks if a != held]
        split_rows = {
            "train": _rows(table, attacks=others, splits=["train"], senders=source),
            "validation": _rows(table, attacks=others, splits=["validation"], senders=source),
            "test": _rows(table, attacks=[held], splits=["test"], senders=target),
        }
        reason = split_eligibility(table.labels, split_rows)
        if reason is not None:
            folds[held] = {"status": "NOT_EVALUABLE", "reason": reason}
            _log(f"LOAO-K {held}: NOT_EVALUABLE ({reason})")
            continue
        used = {s: set(table.source[r].tolist()) for s, r in split_rows.items()}
        if (used["train"] | used["validation"]) & used["test"]:
            raise RuntimeError("source and target senders overlap")
        summaries, raw, _ = run_models(
            table, split_rows, models, config=FULL_CONFIG, seeds=seeds, epochs=epochs,
            label=f"LOAO-K hold out {held}",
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
            "test_senders": int(len(used["test"])),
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
    return {
        "source_senders": len(source),
        "target_senders": len(target),
        "folds": folds,
    }


def run_matrix(table, attacks, models, seed, epochs, swap):
    source, target = sender_halves(table, swap=swap)
    out: dict[str, Any] = {name: {} for name in models}
    for train_attack in attacks:
        test_rows = _rows(table, attacks=attacks, splits=["test"], senders=target)
        split_rows = {
            "train": _rows(table, attacks=[train_attack], splits=["train"], senders=source),
            "validation": _rows(table, attacks=[train_attack], splits=["validation"], senders=source),
            "test": test_rows,
        }
        reason = split_eligibility(table.labels, split_rows)
        if reason is not None:
            _log(f"matrix {train_attack}: NOT_EVALUABLE ({reason})")
            continue
        _, raw, _ = run_models(
            table, split_rows, models, config=FULL_CONFIG, seeds=[seed], epochs=epochs,
            label=f"matrix train {train_attack}",
        )
        for name in models:
            scores = raw[name][0]["test_scores"]
            row: dict[str, float | None] = {}
            for test_attack in attacks:
                mask = table.archive[test_rows] == test_attack
                labels = table.labels[test_rows][mask]
                row[test_attack] = (
                    float(roc_auc_score(labels, scores[mask]))
                    if mask.any() and labels.min() != labels.max()
                    else None
                )
            out[name][train_attack] = row
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--attacks", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--train-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--swap", action="store_true", help="swap source and target halves")
    parser.add_argument("--skip-matrix", action="store_true")
    parser.add_argument("--skip-loao", action="store_true")
    parser.add_argument("--out", default="multi_attack.json")
    args = parser.parse_args()

    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    torch.use_deterministic_algorithms(True)
    table, counts, dropped = load_attack_table(args.data_dir, args.attacks)
    attacks = sorted(counts)
    seeds = [SEED_BASE + i for i in range(args.train_seeds)]
    result: dict[str, Any] = {
        "dataset": "VeReMi NextGen InTAS highway 2, every published attack archive",
        "attacks": attacks,
        "messages_per_attack_archive": counts,
        "dropped_conflicting_label_broadcasts": dropped,
        "protocol": {
            "salt": SALT,
            "halves_swapped": bool(args.swap),
            "training_seeds": seeds,
            "epochs": args.epochs,
            "bootstrap_samples": args.bootstrap_samples,
            "rule": (
                "fit/validation: other attacks, official train/validation, source sender half; "
                "test: held-out attack, official test split, target sender half"
            ),
        },
    }
    if not args.skip_loao:
        result["loao_k"] = run_loao_k(
            table, attacks, args.models, seeds, args.epochs, args.bootstrap_samples, args.swap
        )
        result["loao_k"]["models"] = list(args.models)
    if not args.skip_matrix:
        result["pairwise_matrix"] = {
            "models": list(MATRIX_MODELS),
            "seed": SEED_BASE,
            "auroc": run_matrix(table, attacks, MATRIX_MODELS, SEED_BASE, args.epochs, args.swap),
        }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / args.out).write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _log(f"wrote {args.results_dir / args.out}")


if __name__ == "__main__":
    main()
