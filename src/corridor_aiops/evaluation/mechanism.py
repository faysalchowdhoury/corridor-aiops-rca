"""Why do four attacks stay near chance? Cross-field consistency checks on the raw records.

The detectors of the main study see past-only kinematic windows built from receive times and the
sender's own reported fields. This module asks whether simple *consistency* checks between fields
that the detectors do not compare separate the four attacks that stay near chance (constant
position offset, position mirroring, reversed heading, time delay). For each attack it computes,
on the official test split, the single-feature AUROC (orientation-free, max(a, 1-a)) of:

  latency_ms          receive time minus send time of the message
  heading_vs_motion   absolute angle between reported heading and the direction of travel implied
                      by consecutive positions of the same sender (speed above 2 m/s only)
  speed_vs_motion     |reported speed - distance / dt| between consecutive messages of one sender
  accel_vs_dspeed     |reported acceleration - delta speed / dt|
  rx_distance_step    change in sender-receiver distance between consecutive messages divided by dt,
                      compared with the receiver's own speed (a receiver-side plausibility check)

Reads the published archives only; nothing is simulated or fitted.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from corridor_aiops.data.parse import _iter_veremi_archive

FOCUS = ["constantPositionOffset", "positionMirroring", "reversedHeading", "timeDelayAttack"]
CONTROL = ["randomPositionOffset", "dosAttack", "suddenStop"]


def _xyz(value) -> np.ndarray:
    if isinstance(value, str):
        value = [float(v) for v in value.split(",")]
    return np.asarray(value[:2], dtype=float)


def load_test_split(archive: Path):
    rows = []
    for _split, _fid, _idx, rec in _iter_veremi_archive(archive.read_bytes(), splits=frozenset({"test"})):
        s, r = rec.get("sender") or {}, rec.get("receiver") or {}
        try:
            sp, rp = _xyz(s["pos"]), _xyz(r["pos"])
            rows.append((str(rec["sender_id"]), float(rec["sendTime"]) / 1e9, float(rec["rcvTime"]) / 1e9,
                         sp[0], sp[1], float(s["spd"]), float(s["acl"]), float(s["hed"]),
                         rp[0], rp[1], float(r["spd"]), int(rec["attacker"])))
        except (KeyError, TypeError, ValueError):
            continue
    return np.array(rows, dtype=object)


def features(rows: np.ndarray, convention: str = "north") -> tuple[dict[str, np.ndarray], np.ndarray]:
    sid = rows[:, 0]
    num = rows[:, 1:].astype(float)
    send, rcv, x, y, spd, acl, hed, rx, ry, rspd, lab = (num[:, i] for i in range(11))
    order = np.lexsort((send, sid))
    out = {k: [] for k in ("latency_ms", "heading_vs_motion", "speed_vs_motion", "accel_vs_dspeed", "rx_distance_step")}
    labels = []
    o = order
    for a, b in zip(o[:-1], o[1:]):
        if sid[a] != sid[b]:
            continue
        dt = send[b] - send[a]
        if not 0.05 <= dt <= 2.0:
            continue
        dx, dy = x[b] - x[a], y[b] - y[a]
        dist = math.hypot(dx, dy)
        if convention == "north":
            motion = math.degrees(math.atan2(dx, dy))
        else:
            motion = math.degrees(math.atan2(dy, dx))
        diff = abs((hed[b] - motion + 180.0) % 360.0 - 180.0)
        mean_speed = 0.5 * (spd[a] + spd[b])
        out["latency_ms"].append((rcv[b] - send[b]) * 1000.0)
        out["heading_vs_motion"].append(diff if mean_speed > 2.0 else np.nan)
        out["speed_vs_motion"].append(abs(spd[b] - dist / dt))
        out["accel_vs_dspeed"].append(abs(acl[b] - (spd[b] - spd[a]) / dt))
        d0 = math.hypot(x[a] - rx[a], y[a] - ry[a])
        d1 = math.hypot(x[b] - rx[b], y[b] - ry[b])
        out["rx_distance_step"].append(abs((d1 - d0) / dt))
        labels.append(lab[b])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}, np.asarray(labels, dtype=int)


def auroc(y: np.ndarray, x: np.ndarray) -> float | None:
    ok = np.isfinite(x)
    if ok.sum() < 50 or y[ok].min() == y[ok].max():
        return None
    a = roc_auc_score(y[ok], x[ok])
    return float(max(a, 1 - a))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--attacks", nargs="*", default=FOCUS + CONTROL)
    ap.add_argument("--convention", default="north", choices=["north", "east"])
    args = ap.parse_args()
    result: dict = {"convention": args.convention, "attacks": {}}
    for attack in args.attacks:
        path = next(Path(args.data_dir).glob(f"InTAS_highway_2_{attack}.zip"))
        feats, y = features(load_test_split(path), args.convention)
        benign = y == 0
        block = {"pairs": int(len(y)), "attacker_pairs": int(y.sum()), "features": {}}
        for name, x in feats.items():
            block["features"][name] = {
                "auroc": auroc(y, x),
                "benign_median": float(np.nanmedian(x[benign])) if benign.any() else None,
                "attacker_median": float(np.nanmedian(x[~benign])) if (~benign).any() else None,
            }
        result["attacks"][attack] = block
        best = max((v["auroc"] or 0, k) for k, v in block["features"].items())
        print(f"{attack}: pairs {block['pairs']} attackers {block['attacker_pairs']} best {best[1]} {best[0]:.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
