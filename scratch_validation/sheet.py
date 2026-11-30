"""sheet.py <mp4> <out.png> [n]: contact sheet of n evenly spaced frames."""

import sys

import imageio
import numpy as np

frames = imageio.mimread(sys.argv[1], memtest=False)
n = int(sys.argv[3]) if len(sys.argv) > 3 else 12
idx = np.linspace(0, len(frames) - 1, n).astype(int)
picks = [frames[i][::2, ::2] for i in idx]
rows = [np.concatenate(picks[i : i + 4], axis=1) for i in range(0, n, 4)]
imageio.imwrite(sys.argv[2], np.concatenate(rows, axis=0))
print(len(frames), idx.tolist())
