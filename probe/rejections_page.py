"""rejections.html: per state, one image per PickFood rejection reason."""

import html
import json
import shutil
import sys
from pathlib import Path

src, public = Path(sys.argv[1]), Path(sys.argv[2])
dest = public / "rejections"
dest.mkdir(parents=True, exist_ok=True)
ORDER = [
    ("ees0", 21, "baseline", "tipped on the plate"),
    ("ees0", 40, "baseline", "in the plate-rack gap"),
    ("ees0", 85, "baseline", "gathered column on the rack"),
    ("ees2", 90, "baseline", "un-blocked by a 0.5 m counter: baseline"),
    ("ees2", 90, "w0.5", "un-blocked by a 0.5 m counter: 0.5 m wide"),
]
parts = [
    "<!doctype html><meta charset=utf-8><title>PickFood rejections</title>",
    "<style>body{font:14px system-ui;margin:16px;background:#fafafa;color:#222}"
    "figure{display:inline-block;width:520px;margin:6px;vertical-align:top}"
    "img{width:520px;border:1px solid #ccc}h2{margin-top:28px}</style>",
    "<h1>Why PickFood rejects its candidates (rack-80k, 1f750cb)</h1>",
    "<p>Each state is restored from the run's recording and PickFood is planned again with "
    "the run's own checks. Hooks in the probe process only (not library code) record "
    "each candidate: how far it got, and the base and arm at which the run's own "
    "<code>check_configuration</code> rejected it, plus the robot contacts (dist &le; 0) in "
    "the planner's scratch data at that moment. There is one image per rejection reason. "
    "The candidate shown is the one that got furthest: the shallowest worst contact "
    "at its rejecting check. Red spheres: contact points. Magenta dot: target food centre. "
    "Cyan ghost: the pre-grasp gripper pose that hover IK could not reach "
    "collision-free. Left: close-up; right: oblique.</p>",
]
for run, seq, variant, label in ORDER:
    meta_path = src / f"{run}_seq{seq:04d}_{variant}.json"
    if not meta_path.exists():
        parts.append(f"<h2>{run} seq {seq} [{variant}]: {label}</h2><p>not rendered</p>")
        continue
    meta = json.loads(meta_path.read_text())
    parts.append(
        f"<h2>{run} seq {seq} [{variant} counter]: {label}</h2>"
        f"<p>Outcome: {html.escape(meta['outcome'])}</p>"
    )
    for image in meta["images"]:
        shutil.copy(src / image["file"], dest / image["file"])
        parts.append(
            f'<figure><a href="rejections/{image["file"]}"><img loading=lazy '
            f'src="rejections/{image["file"]}"></a><figcaption>'
            f"{html.escape(image['reason'])}: {image['count']}/{image['total']} candidates"
            "</figcaption></figure>"
        )
(public / "rejections.html").write_text("\n".join(parts))
print("ok")
