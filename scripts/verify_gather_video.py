"""Check a probe_gather_execute.py run: video frames change, and the arm moves the scraper.

Prints frame count/fps, the fraction of consecutive frames that differ, and per
phase label group: arm joint travel, hand travel, scraper travel, and the spread
of the hand-to-scraper distance (a rigid grasp keeps it nearly constant; a pose
write would move the scraper without the hand).
"""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def main():
    run = Path(sys.argv[1])
    reader = imageio.get_reader(str(run / "gather.mp4"))
    meta = reader.get_meta_data()
    previous, diffs, count = None, [], 0
    for frame in reader:
        frame = frame.astype(np.int16)
        if previous is not None:
            diffs.append(float(np.abs(frame - previous).mean()))
        previous, count = frame, count + 1
    diffs = np.array(diffs)
    print(
        f"frames {count}, fps {meta.get('fps')}, duration {count / meta.get('fps'):.1f}s, "
        f"consecutive frames differing (mean abs diff > 0.05): {(diffs > 0.05).sum()}/{len(diffs)}"
    )
    trace = json.loads((run / "trace.json").read_text())
    groups: dict[str, list] = {}
    for row in trace:
        key = row["label"]
        groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        arm = np.array([r["arm"] for r in rows])
        site = np.array([r["site"] for r in rows])
        wiper = np.array([r["wiper"] for r in rows])
        base = np.array([r["base"] for r in rows])
        gap = np.linalg.norm(site - wiper, axis=1)
        held = sum(r["held"] for r in rows)
        print(
            f"{key}: ticks {len(rows)}, held {held}/{len(rows)}, "
            f"arm joint path {np.abs(np.diff(arm, axis=0)).sum():.2f} rad, "
            f"hand path {np.linalg.norm(np.diff(site, axis=0), axis=1).sum():.3f} m, "
            f"scraper path {np.linalg.norm(np.diff(wiper, axis=0), axis=1).sum():.3f} m, "
            f"base path {np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1).sum():.3f} m, "
            f"hand-scraper distance spread {1000 * (gap.max() - gap.min()):.1f} mm, "
            f"max per-tick offset change "
            f"{1000 * np.linalg.norm(np.diff(wiper - site, axis=0), axis=1).max():.1f} mm"
        )
    # Largest single-tick scraper jump not matched by the hand: a teleport signature.
    site = np.array([r["site"] for r in trace])
    wiper = np.array([r["wiper"] for r in trace])
    mismatch = np.linalg.norm(np.diff(wiper - site, axis=0), axis=1)
    print(f"max per-tick change of (scraper - hand) offset: {1000 * mismatch.max():.1f} mm")


if __name__ == "__main__":
    main()
