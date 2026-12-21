"""L19: per-attack feature signatures and an absolute-coordinate control (real data)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from corridor_aiops.data.trajectory import (
    FEATURE_NAMES,
    RAW_COORDINATE_FEATURE_NAMES,
    TRANSLATION_INVARIANT_KINEMATIC_FEATURES,
)
from corridor_aiops.evaluation.benchmark import FULL_WINDOW, FeatureConfig, run_models, split_eligibility
from corridor_aiops.evaluation.multiattack import _log, _rows, load_attack_table, sender_halves

RAW_CONFIG = FeatureConfig(
    "raw_coordinates_all_features",
    FEATURE_NAMES + RAW_COORDINATE_FEATURE_NAMES,
    FULL_WINDOW,
    True,
    "All 11 translation-invariant features plus absolute x, y, z and heading",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--control-attacks", nargs="*", default=[
        "constantPositionOffset", "positionMirroring", "reversedHeading", "timeDelay"])
    args = ap.parse_args()
    table, counts, _ = load_attack_table(Path(args.data_dir))
    attacks = sorted(counts)
    _, target = sender_halves(table, swap=args.swap)
    names = list(table.feature_names)
    print("values shape", table.values.shape, flush=True)
    out: dict = {"features": names, "single_feature": {}, "control": {}}
    for attack in attacks:
        rows = _rows(table, attacks=[attack], splits=["test"], senders=target)
        y = table.labels[rows]
        if y.min() == y.max():
            continue
        last = table.values[rows][:, -1, :]
        valid = table.feature_mask[rows][:, -1, :]
        sig = {}
        for j, n in enumerate(names):
            x = np.where(valid[:, j], last[:, j], 0.0)
            if np.ptp(x) == 0:
                sig[n] = 0.5
                continue
            a = float(roc_auc_score(y, x))
            sig[n] = max(a, 1 - a)
        out["single_feature"][attack] = sig
        _log(f"signature {attack}: best {max(sig, key=sig.get)} {max(sig.values()):.3f}")
    source, _t = sender_halves(table, swap=args.swap)
    for attack in args.control_attacks:
        if attack not in attacks:
            continue
        res = {}
        split_rows = {
            "train": _rows(table, attacks=[attack], splits=["train"], senders=source),
            "validation": _rows(table, attacks=[attack], splits=["validation"], senders=source),
            "test": _rows(table, attacks=[attack], splits=["test"], senders=target),
        }
        if split_eligibility(table.labels, split_rows) is not None:
            continue
        for label, cfg in (("translation_invariant", None), ("with_absolute_coordinates", RAW_CONFIG)):
            from corridor_aiops.evaluation.benchmark import FULL_CONFIG
            summ, _raw, _ = run_models(
                table, split_rows, ["random_forest", "hist_gradient_boosting"],
                config=cfg or FULL_CONFIG, seeds=[42, 43, 44], epochs=1, label=f"control {attack} {label}",
            )
            res[label] = {m: summ[m]["mean_std_across_training_seeds"]["auroc"]["mean"] for m in summ}
        out["control"][attack] = res
        _log(f"control {attack}: {res}")
    Path(args.out).write_text(json.dumps(out, indent=2))
    _log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
