"""LaTeX table and macros for the consistency test (reads mechanism JSON only)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from corridor_aiops.evaluation.multiattack_report import SHORT

FEATS = ("latency_ms", "heading_vs_motion", "speed_vs_motion", "accel_vs_dspeed", "rx_distance_step")
HEAD = ("Latency", "Head.-motion", "Speed-motion", "Accel.-$\\Delta$speed", "Rx range step")
FOCUS = ["constantPositionOffset", "positionMirroring", "reversedHeading", "timeDelayAttack"]
CONTROL = ["randomPositionOffset", "dosAttack", "suddenStop"]


def write_report(json_path: Path, out_dir: Path) -> dict:
    d = json.loads(json_path.read_text(encoding="utf-8"))["attacks"]
    lines = [r"\begin{tabular}{llr" + "r" * len(FEATS) + "}", r"\toprule",
             "Attack & Group & Att. & " + " & ".join(HEAD) + r" \\", r"\midrule"]
    for group, names in (("Fails", FOCUS), ("Control", CONTROL)):
        for a in names:
            b = d[a]
            vals = [b["features"][f]["auroc"] for f in FEATS]
            best = max(vals)
            cells = []
            for v in vals:
                c = f"{v:.3f}"
                cells.append(r"\textbf{" + c + "}" if abs(v - best) < 1e-12 and best >= 0.9 else c)
            lines.append(" & ".join([SHORT[a], group, f"{b['attacker_pairs']:,}"] + cells) + r" \\")
        if group == "Fails":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "results_mechanism.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    best_other = {a: max(d[a]["features"][f]["auroc"] for f in FEATS) for a in FOCUS}
    rev = d["reversedHeading"]["features"]["heading_vs_motion"]
    macros = {
        "MCRevHeadAUROC": f"{rev['auroc']:.3f}",
        "MCRevHeadBenign": f"{rev['benign_median']:.0f}",
        "MCRevHeadAttacker": f"{rev['attacker_median']:.0f}",
        "MCOffsetBest": f"{best_other['constantPositionOffset']:.2f}",
        "MCMirrorBest": f"{best_other['positionMirroring']:.2f}",
        "MCDelayBest": f"{best_other['timeDelayAttack']:.2f}",
        "MCControlMin": f"{min(max(d[a]['features'][f]['auroc'] for f in FEATS) for a in CONTROL):.2f}",
    }
    (out_dir / "mechanism_macros.tex").write_text(
        "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()), encoding="utf-8")
    return macros


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    print(json.dumps(write_report(a.json, a.out_dir), indent=1))


if __name__ == "__main__":
    main()
