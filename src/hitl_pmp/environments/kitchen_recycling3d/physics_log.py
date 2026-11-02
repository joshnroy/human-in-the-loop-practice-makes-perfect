"""Per-control-step physics sidecar: enough to re-render a run exactly and to resume it.

``recording.jsonl`` holds one flat summary state per action; this file holds the MuJoCo
``qpos`` drawn after every control step, every pose a human set without stepping,
and a full simulator snapshot at every action boundary. It is a separate file so
``recording.jsonl`` and ``stats.json`` stay byte-for-byte what they were.

The file is a sequence of independent records, each ``<4-byte kind><u32 length>`` then
that many bytes of zlib-compressed payload, flushed as it is written. A process that dies
leaves every complete record readable; a record cut off mid-write is dropped. Rows are
buffered at most ``chunk_rows`` at a time and every snapshot flushes them first, so a
crash loses at most the steps of the action in progress.

Snapshot payloads are pickles of ``KitchenRecyclingEnvironment.snapshot``: they restore
under the code that wrote them, not across arbitrary refactors. Episode events only ever
grow, so each snapshot stores the events added since the previous snapshot of the same
scene, and the reader stitches them back together.
"""

import io
import json
import pickle
import struct
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, BinaryIO, ClassVar

import numpy as np
from pydantic import BaseModel, ConfigDict, PrivateAttr

from .types import PhysicsRowKind, PhysicsScene, PhysicsSnapshotInfo


class PhysicsLogRecords:
    """The framing both ends share."""

    HEADER: ClassVar[struct.Struct] = struct.Struct("<4sI")
    FORMAT: ClassVar[bytes] = b"KPLG"
    SCENE: ClassVar[bytes] = b"SCEN"
    ROWS: ClassVar[bytes] = b"ROWS"
    SNAPSHOT: ClassVar[bytes] = b"SNAP"
    VERSION: ClassVar[int] = 1

    @staticmethod
    def row_dtype(*, nq: int) -> np.dtype:
        return np.dtype([
            ("scene", np.int32),
            ("sim_step", np.int64),
            ("kind", np.uint8),
            ("counted", np.bool_),
            ("qpos", np.float64, (nq,)),
        ])

    @staticmethod
    def episode_events(*, snapshot: dict[str, Any]) -> list[dict]:
        episode = snapshot["simulator"]["episode"]
        return episode["events"] if isinstance(episode, dict) else episode.events

    @staticmethod
    def with_events(*, snapshot: dict[str, Any], events: list[dict]) -> dict[str, Any]:
        simulator = dict(snapshot["simulator"])
        episode = simulator["episode"]
        simulator["episode"] = (
            {**episode, "events": events}
            if isinstance(episode, dict)
            else episode.model_copy(update={"events": events})
        )
        return {**snapshot, "simulator": simulator}


class KitchenPhysicsLogWriter(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    FILENAME: ClassVar[str] = "kitchen_physics_log.bin"

    path: Path
    chunk_rows: int = 200

    _file: BinaryIO | None = PrivateAttr(default=None)
    _opened: bool = PrivateAttr(default=False)
    _scene: PhysicsScene | None = PrivateAttr(default=None)
    _rows: list[tuple[int, int, int, bool, np.ndarray]] = PrivateAttr(default_factory=list)
    _rows_written: int = PrivateAttr(default=0)
    _events_offset: int = PrivateAttr(default=0)

    def begin_scene(self, *, scene: PhysicsScene) -> None:
        self._flush_rows()
        self._scene = scene
        self._events_offset = 0
        self._write(kind=PhysicsLogRecords.SCENE, payload=scene.model_dump_json().encode())

    def record_row(
        self, *, sim_step: int, kind: PhysicsRowKind, counted: bool, qpos: np.ndarray
    ) -> None:
        assert self._scene is not None, "begin_scene first"
        self._rows.append((self._scene.index, sim_step, int(kind), counted, qpos))
        if len(self._rows) >= self.chunk_rows:
            self._flush_rows()

    def record_snapshot(
        self, *, info: PhysicsSnapshotInfo, take: Callable[..., dict[str, Any]]
    ) -> None:
        """``take(events_from=n)`` returns the snapshot without its first n events."""
        self._flush_rows()
        snapshot = take(events_from=self._events_offset)
        info = info.model_copy(
            update={"row": self._rows_written, "events_offset": self._events_offset}
        )
        self._events_offset += len(PhysicsLogRecords.episode_events(snapshot=snapshot))
        self._write(
            kind=PhysicsLogRecords.SNAPSHOT,
            payload=info.model_dump_json().encode()
            + b"\n"
            + pickle.dumps(snapshot, protocol=pickle.HIGHEST_PROTOCOL),
        )

    def close(self) -> None:
        self._flush_rows()
        if self._file is not None:
            self._file.close()
            self._file = None

    def _flush_rows(self) -> None:
        if not self._rows:
            return
        assert self._scene is not None
        rows = np.empty(len(self._rows), dtype=PhysicsLogRecords.row_dtype(nq=self._scene.nq))
        for index, (scene, sim_step, kind, counted, qpos) in enumerate(self._rows):
            rows[index] = (scene, sim_step, kind, counted, qpos)
        self._rows = []
        buffer = io.BytesIO()
        np.save(buffer, rows, allow_pickle=False)
        self._write(kind=PhysicsLogRecords.ROWS, payload=buffer.getvalue())
        self._rows_written += len(rows)

    def _write(self, *, kind: bytes, payload: bytes) -> None:
        if self._file is not None:
            self._frame(kind=kind, payload=payload)
            return
        if self._opened:
            # Written after close: append, never truncate what is already logged.
            self._file = self.path.open("ab")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._file = self.path.open("wb")
            self._opened = True
            self._frame(
                kind=PhysicsLogRecords.FORMAT,
                payload=json.dumps({"version": PhysicsLogRecords.VERSION}).encode(),
            )
        self._frame(kind=kind, payload=payload)

    def _frame(self, *, kind: bytes, payload: bytes) -> None:
        assert self._file is not None
        compressed = zlib.compress(payload, 6)
        self._file.write(PhysicsLogRecords.HEADER.pack(kind, len(compressed)) + compressed)
        self._file.flush()


class KitchenPhysicsLogReader(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    path: Path

    _scenes: list[PhysicsScene] = PrivateAttr(default_factory=list)
    _rows: np.ndarray | None = PrivateAttr(default=None)
    _snapshots: list[PhysicsSnapshotInfo] = PrivateAttr(default_factory=list)
    _payloads: list[bytes] = PrivateAttr(default_factory=list)
    _truncated: bool = PrivateAttr(default=False)

    def model_post_init(self, __context: object) -> None:
        chunks: list[np.ndarray] = []
        data = self.path.read_bytes()
        header = PhysicsLogRecords.HEADER
        offset = 0
        while offset < len(data):
            if offset + header.size > len(data):
                self._truncated = True
                break
            kind, length = header.unpack_from(data, offset)
            start = offset + header.size
            if start + length > len(data):
                self._truncated = True
                break
            payload = zlib.decompress(data[start : start + length])
            offset = start + length
            if kind == PhysicsLogRecords.FORMAT:
                version = json.loads(payload)["version"]
                if version != PhysicsLogRecords.VERSION:
                    raise ValueError(f"Unsupported kitchen physics log version {version}")
            elif kind == PhysicsLogRecords.SCENE:
                self._scenes.append(PhysicsScene.model_validate_json(payload))
            elif kind == PhysicsLogRecords.ROWS:
                chunks.append(np.load(io.BytesIO(payload), allow_pickle=False))
            elif kind == PhysicsLogRecords.SNAPSHOT:
                info, _, body = payload.partition(b"\n")
                self._snapshots.append(PhysicsSnapshotInfo.model_validate_json(info))
                self._payloads.append(body)
            else:
                raise ValueError(f"Unknown kitchen physics log record {kind!r}")
        nq = {scene.nq for scene in self._scenes}
        if len(nq) > 1:
            raise ValueError(f"Scenes in one physics log disagree on nq: {sorted(nq)}")
        dtype = PhysicsLogRecords.row_dtype(nq=nq.pop() if nq else 0)
        self._rows = np.concatenate(chunks) if chunks else np.empty(0, dtype=dtype)

    @property
    def scenes(self) -> list[PhysicsScene]:
        return self._scenes

    @property
    def rows(self) -> np.ndarray:
        assert self._rows is not None
        return self._rows

    @property
    def snapshots(self) -> list[PhysicsSnapshotInfo]:
        return self._snapshots

    @property
    def truncated(self) -> bool:
        return self._truncated

    def snapshot(self, *, index: int) -> dict[str, Any]:
        """The whole snapshot, ready for ``KitchenRecyclingEnvironment.restore``."""
        scene = self._snapshots[index].scene
        events: list[dict] = []
        snapshot: dict[str, Any] = {}
        for position in range(index + 1):
            if self._snapshots[position].scene != scene:
                continue
            snapshot = pickle.loads(self._payloads[position])
            tail = PhysicsLogRecords.episode_events(snapshot=snapshot)
            events = events[: self._snapshots[position].events_offset] + list(tail)
        return PhysicsLogRecords.with_events(snapshot=snapshot, events=events)
