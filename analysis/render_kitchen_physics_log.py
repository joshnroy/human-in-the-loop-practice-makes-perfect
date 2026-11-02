"""Render a kitchen run's physics log into a full-motion video, exactly as it ran.

Every frame is a logged MuJoCo pose drawn into a rebuilt scene; nothing is simulated.
Rows are counted across the whole log, human handling and teleports included, so
`--last 3000` is the 3000 logged poses before the log ends -- before a crash, for a
run that crashed::

    scripts/with_env.sh python analysis/render_kitchen_physics_log.py \\
        --log <run-dir>/kitchen_physics_log.bin --output crash.mp4 --last 3000 --pretty
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from hitl_pmp.core.renderer.renderer import VideoStream
from hitl_pmp.environments.kitchen_recycling3d.physics_log import KitchenPhysicsLogReader
from hitl_pmp.environments.kitchen_recycling3d.replay import KitchenPhysicsReplay
from hitl_pmp.environments.kitchen_recycling3d.types import PhysicsRowKind


class PhysicsLogVideo:
    @staticmethod
    def window(
        *, rows: int, start: int | None, stop: int | None, last: int | None
    ) -> tuple[int, int]:
        if last is not None:
            if start is not None:
                raise ValueError("--last and --start are exclusive")
            end = rows if stop is None else stop
            return max(0, end - last), end
        return slice(start, stop).indices(rows)[:2]

    @staticmethod
    def caption(*, reader: KitchenPhysicsLogReader, row: int, frame: np.ndarray) -> np.ndarray:
        entry = reader.rows[row]
        scene = reader.scenes[int(entry["scene"])]
        kind = PhysicsRowKind(int(entry["kind"])).name.lower()
        text = (
            f"{scene.phase} seed {scene.seed} | row {row} | sim step {int(entry['sim_step'])}"
            f" | {kind}{'' if entry['counted'] else ' (uncounted)'}"
        )
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, image.width, 18), fill=(17, 24, 39))
        draw.text((6, 3), text, fill=(251, 191, 36))
        return np.asarray(image)

    @staticmethod
    def render(
        *,
        log: Path,
        output: Path,
        start: int | None,
        stop: int | None,
        last: int | None,
        pretty: bool | None,
        stride: int,
        fps: int,
    ) -> int:
        reader = KitchenPhysicsLogReader(path=log)
        first, end = PhysicsLogVideo.window(
            rows=len(reader.rows), start=start, stop=stop, last=last
        )
        video = VideoStream(output_path=output, fps=fps)
        frames = 0
        try:
            for row, frame in KitchenPhysicsReplay.frames(
                reader=reader, start=first, stop=end, pretty=pretty
            ):
                if (row - first) % stride:
                    continue
                video.append(frame=PhysicsLogVideo.caption(reader=reader, row=row, frame=frame))
                frames += 1
        finally:
            video.close()
        return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=None, help="First row (inclusive).")
    parser.add_argument("--stop", type=int, default=None, help="Last row (exclusive).")
    parser.add_argument("--last", type=int, default=None, help="Only the last N rows.")
    parser.add_argument(
        "--pretty",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the logged scene background (the default draws it as run).",
    )
    parser.add_argument("--stride", type=int, default=1, help="Draw every Nth row.")
    parser.add_argument("--fps", type=int, default=10, help="10 is real time.")
    args = parser.parse_args()
    frames = PhysicsLogVideo.render(
        log=args.log,
        output=args.output,
        start=args.start,
        stop=args.stop,
        last=args.last,
        pretty=args.pretty,
        stride=args.stride,
        fps=args.fps,
    )
    print(f"{frames} frames -> {args.output}")


if __name__ == "__main__":
    main()
