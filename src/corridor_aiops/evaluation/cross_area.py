"""Cross-area leave-one-attack-out with configurable training and test areas.

For every attack category ``a`` the detectors fit, normalize, checkpoint-select and threshold
on the official train and validation splits of all *other* attacks in the training areas. They
are then scored, unchanged, on the official test split of the archive of ``a`` in every test
area, and AUROC is reported per test area. A test area may also be a training area: the
held-out attack is absent from every fit archive, so no test message, sender or composite
cluster (clusters embed the scenario name) is shared with the fit data. Nothing is simulated.

An area is a directory holding ``InTAS_<area>_<attack>.zip`` archives of the VeReMi NextGen
release, passed as ``--train area=dir`` and ``--test area=dir`` (repeatable).
"""

from __future__ import annotations

import argparse
import hashlib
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


SUBSAMPLE_SALT = "corridor-aiops-cross-area-v1"


def _keep_sender(source_id: str, fraction: float) -> bool:
    """Deterministic sender sample: the same senders are kept in every run and every fold."""
    digest = hashlib.sha256(f"{SUBSAMPLE_SALT}|{source_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") / 2**32 < fraction


def _parse_areas(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        name, _, directory = item.partition("=")
        if not name or not directory:
            raise SystemExit(f"area must be name=dir, got {item!r}")
        out[name] = Path(directory)
    return out


def load_areas(train_areas: dict[str, Path], test_areas: dict[str, Path], subsample: dict[str, float] | None = None):
    """Parse every needed archive once; test-only areas read the official test split only."""
    events: list = []
    archive_of_event: list[str] = []
    counts: dict[str, dict[str, int]] = {}
    dropped: dict[str, dict[str, int]] = {}
    for area in sorted(set(train_areas) | set(test_areas)):
        directory = train_areas.get(area) or test_areas[area]
        splits = ("test",) if area not in train_areas else None
        counts[area], dropped[area] = {}, {}
        for archive in sorted(Path(directory).glob(f"InTAS_{area}_*.zip")):
            _, category = veremi_archive_identity(archive)
            log: dict[str, int] = {}
            parsed = list(veremi_events(archive, splits=splits, conflicts="drop", conflict_log=log))
            fraction = (subsample or {}).get(area, 1.0)
            if fraction < 1.0:  # sample senders of the fit splits only; test splits stay complete
                parsed = [e for e in parsed if e.corridor_id.endswith("-test") or _keep_sender(e.source_id, fraction)]
            counts[area][category] = len(parsed)
            dropped[area][category] = log["dropped_broadcasts"]
            events.extend(parsed)
            archive_of_event.extend([category] * len(parsed))
            _log(f"parsed {archive.name}: {len(parsed)} messages")
            del parsed
    return build_event_table(events, archive_of_event), counts, dropped


def run_cross_area(table, attacks, train_areas, test_areas, models, seeds, epochs, samples):
    corridor = table.corridor.astype(str)
    in_area = {a: np.char.startswith(corridor, f"InTAS_{a}_") for a in set(train_areas) | set(test_areas)}
    fit_mask = np.zeros(len(corridor), dtype=bool)
    for a in train_areas:
        fit_mask |= in_area[a]
    folds: dict[str, Any] = {}
    for held in attacks:
        others = [a for a in attacks if a != held]
        fit = fit_mask & np.isin(table.archive, others)
        test_rows = {
            a: np.flatnonzero(in_area[a] & (table.archive == held) & (table.split == "test"))
            for a in test_areas
        }
        usable = {a: r for a, r in test_rows.items() if len(r) and set(np.unique(table.labels[r]).tolist()) == {0, 1}}
        split_rows = {
            "train": np.flatnonzero(fit & (table.split == "train")),
            "validation": np.flatnonzero(fit & (table.split == "validation")),
            "test": np.concatenate(list(usable.values())) if usable else np.array([], dtype=int),
        }
        reason = split_eligibility(table.labels, split_rows)
        if reason is not None:
            folds[held] = {"status": "NOT_EVALUABLE", "reason": reason}
            _log(f"cross-area LOAO {held}: not evaluable ({reason})")
            continue
        summaries, raw, _ = run_models(
            table, split_rows, models, config=FULL_CONFIG, seeds=seeds, epochs=epochs,
            label=f"cross-area LOAO hold out {held}",
        )
        block: dict[str, Any] = {
            "status": "EVALUABLE",
            "fit_records": {k: int(len(split_rows[k])) for k in ("train", "validation")},
            "train_attack_types": len(others),
            "areas": {},
        }
        offset = 0
        for area, rows in usable.items():
            sl = slice(offset, offset + len(rows))
            offset += len(rows)
            labels = table.labels[rows]
            clusters = np.asarray([f"{c}|{s}" for c, s in zip(table.corridor[rows], table.source[rows], strict=True)])
            ablock: dict[str, Any] = {
                "records": int(len(rows)),
                "test_attackers": int(labels.sum()),
                "test_senders": int(len(set(table.source[rows].tolist()))),
                "models": {},
            }
            for name in models:
                per_seed = [{"auroc": float(roc_auc_score(labels, run["test_scores"][sl]))} for run in raw[name]]
                ablock["models"][name] = {
                    "per_seed": per_seed,
                    "mean_std_across_training_seeds": summarize_seeds(per_seed),
                    "first_seed_cluster_bootstrap_auroc_95ci": cluster_auroc_interval(
                        labels, raw[name][0]["test_scores"][sl], clusters, samples=samples, seed=BOOTSTRAP_SEED
                    ),
                }
            block["areas"][area] = ablock
        for area in test_areas:
            if area not in usable:
                block["areas"][area] = {"status": "NOT_EVALUABLE", "reason": "test rows empty or one class"}
        folds[held] = block
    return folds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", action="append", required=True, help="area=dir, repeatable")
    parser.add_argument("--test", action="append", required=True, help="area=dir, repeatable")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--attacks", nargs="*", default=None)
    parser.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    parser.add_argument("--train-seeds", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--bootstrap-samples", type=int, default=500)
    parser.add_argument("--subsample", action="append", default=[], help="area=fraction of fit-split senders to keep, repeatable")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    import torch

    torch.set_num_threads(os.cpu_count() or 1)
    torch.use_deterministic_algorithms(True)
    train_areas, test_areas = _parse_areas(args.train), _parse_areas(args.test)
    subsample = {k: float(v) for k, _, v in (item.partition("=") for item in args.subsample)}
    table, counts, dropped = load_areas(train_areas, test_areas, subsample)
    attacks = sorted(set.intersection(*(set(c) for c in counts.values())))
    if args.attacks:
        attacks = [a for a in attacks if a in args.attacks]
    seeds = [SEED_BASE + i for i in range(args.train_seeds)]
    result: dict[str, Any] = {
        "dataset": "VeReMi NextGen InTAS cross-area leave-one-attack-out",
        "train_areas": sorted(train_areas),
        "test_areas": sorted(test_areas),
        "attacks": attacks,
        "messages_per_archive": counts,
        "dropped_conflicting_label_broadcasts": dropped,
        "protocol": {
            "training_seeds": seeds,
            "epochs": args.epochs,
            "fit_sender_subsample": subsample,
            "bootstrap_samples": args.bootstrap_samples,
            "rule": (
                "fit/validation: other attacks, official train/validation splits of the training "
                "areas, all senders; test: held-out attack, official test split of each test area"
            ),
        },
        "folds": run_cross_area(table, attacks, train_areas, test_areas, args.models, seeds, args.epochs, args.bootstrap_samples),
        "models": list(args.models),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / args.out).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log(f"wrote {args.results_dir / args.out}")


if __name__ == "__main__":
    main()
