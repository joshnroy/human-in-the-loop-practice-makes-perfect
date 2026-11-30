"""Full-motion check: fps, frame count, per-frame pixel change; save a contact sheet."""

import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image

path, sheet = sys.argv[1], sys.argv[2]
r = imageio.get_reader(path)
fps = r.get_meta_data()["fps"]
frames, diffs, prev = [], [], None
for i, f in enumerate(r):
    g = f[120:, :, :].astype(np.int16)
    if prev is not None:
        diffs.append(float(np.abs(g - prev).mean()))
    prev = g
    if i % 40 == 0:
        frames.append(Image.fromarray(f).resize((f.shape[1] // 4, f.shape[0] // 4)))
diffs = np.array(diffs)
print(f"fps={fps} frames={len(diffs) + 1} duration={((len(diffs) + 1) / fps):.1f}s "
      f"static_frames(diff<0.05)={int((diffs < 0.05).sum())} median_diff={np.median(diffs):.3f} max_run_static={max((len(s) for s in ''.join('s' if x < 0.05 else 'm' for x in diffs).split('m')), default=0)}")
cols = 8
rows = (len(frames) + cols - 1) // cols
W, H = frames[0].size
canvas = Image.new("RGB", (cols * W, rows * H))
for k, im in enumerate(frames):
    canvas.paste(im, ((k % cols) * W, (k // cols) * H))
canvas.save(sheet)
