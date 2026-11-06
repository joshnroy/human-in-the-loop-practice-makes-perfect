"""stuck-states.html: every refused PickFood start state, by run and by visual category."""

import html
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

stills, public = Path(sys.argv[1]), Path(sys.argv[2])
dest = public / "stills"
dest.mkdir(parents=True, exist_ok=True)
index = json.loads((stills / "index.json").read_text())
PLATE_BACK_X = 1.3625  # plate centre 1.2325 + radius 0.130
RACK_FRONT_X = 1.3725


def category(e: dict) -> str:
    x, _, z = e["centre"]
    tilted = e["tilt_deg"] > 20
    if e["location"] == "OnRack":
        return "flat on the rack (gathered column)" if not tilted else "tilted on the rack"
    if 1.33 <= x <= 1.39 and z < 0.915:
        return "on the counter in the plate-rack gap"
    if x < 1.34 and tilted:
        return "on the plate, on its side or upside down"
    if x < 1.34:
        return "on the plate, flat"
    return "other"


for e in index:
    e["category"] = category(e)
    shutil.copy(stills / e["file"], dest / e["file"])
n = len(index)
cats = Counter(e["category"] for e in index)


def card(e: dict) -> str:
    cap = (
        f"{e['run']} step {e['step']} session {e['cycle']} seq {e['seq']}<br>"
        f"{e['target']} ({e['location']}, tilt {e['tilt_deg']:.0f}&deg;)<br>"
        f"<span class=r>{html.escape(e['short'])}</span>"
    )
    return (
        f'<figure><a href="stills/{e["file"]}"><img loading=lazy src="stills/{e["file"]}"></a>'
        f"<figcaption>{cap}</figcaption></figure>"
    )


parts = [
    "<!doctype html><meta charset=utf-8><title>Stuck PickFood states</title>",
    "<style>body{font:14px system-ui;margin:16px;background:#fafafa;color:#222}"
    "figure{display:inline-block;width:330px;margin:6px;vertical-align:top}"
    "img{width:330px;border:1px solid #ccc}.r{color:#b00}h2{margin-top:28px}"
    "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px}</style>",
    "<h1>Refused PickFood start states (rack-80k, commit 1f750cb)</h1>",
    f"<p>Every practice PickFood call in EES s0/s1/s2 that refused with "
    f"&ldquo;No collision-free food grasp&rdquo;: {n}/{n} rendered. The pose is the last "
    f"recorded tick before the call, on the baseline counter, lab2 scene. Left: oblique; "
    f"right: top close-up (plate at top, rack below). Magenta ring: the food PickFood was "
    f"asked to grasp. Curtis s0/s1/s2 made no practice PickFood calls. The red line is "
    f"the run's own full tally of rejected candidates, shortened to its stance/hover "
    f"counts.</p>",
    "<h2>By visual category (geometric rule on the target's pose)</h2><table>"
    "<tr><th>category</th><th>states</th></tr>",
]
for c, k in cats.most_common():
    parts.append(f'<tr><td><a href="#{c}">{c}</a></td><td>{k}/{n}</td></tr>')
parts.append("</table>")
parts.append(
    "<p>Rule: OnRack &rarr; rack; x in [1.33, 1.39] and z below 0.915 &rarr; the gap "
    f"between the plate's back edge (x = {PLATE_BACK_X}) and the rack's front edge "
    f"(x = {RACK_FRONT_X}); else x below 1.34 &rarr; plate, split at 20&deg; tilt.</p>"
)
for run in sorted({e["run"] for e in index}):
    rows = [e for e in index if e["run"] == run]
    parts.append(f"<h2>{run}: {len(rows)}/{n}</h2>")
    parts.extend(card(e) for e in rows)
for c, k in cats.most_common():
    parts.append(f'<h2 id="{c}">{c}: {k}/{n}</h2>')
    parts.extend(card(e) for e in index if e["category"] == c)
(public / "stuck-states.html").write_text("\n".join(parts))
(stills / "categories.json").write_text(json.dumps(index, indent=1))
print(n, dict(cats.most_common()))
