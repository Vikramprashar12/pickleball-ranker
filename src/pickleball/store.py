"""Sessions on disk. One folder each, with a JSON file for state and plain files for the rest."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np

from .identity import Appearance

ID = re.compile(r"[0-9a-f]{16}")
MAX_PARTS = 100


class NotFound(Exception):
    pass


class Store:
    def __init__(self, root: Path):
        self.root = Path(root) / "sessions"
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # State

    def create(self) -> dict:
        state = {
            "id": secrets.token_hex(8),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "status": "setup",
            "progress": 0.0,
            "error": None,
            "players": [],
            "corners": None,
            "frame_size": None,
            "names": {},
            "verdicts": {},
            "videos": [],
        }
        (self.root / state["id"]).mkdir()
        self._write(state)
        return state

    def folder(self, session_id: str) -> Path:
        path = self.root / session_id
        if not ID.fullmatch(session_id) or not path.is_dir():
            raise NotFound(session_id)
        return path

    def get(self, session_id: str) -> dict:
        return json.loads((self.folder(session_id) / "session.json").read_text("utf-8"))

    def update(self, session_id: str, **changes) -> dict:
        with self._lock:
            state = {**self.get(session_id), **changes}
            self._write(state)
            return state

    def all(self) -> list[dict]:
        """Every session, oldest first."""
        found = [self.get(p.parent.name) for p in self.root.glob("*/session.json")]
        return sorted(found, key=lambda s: s["created"])

    def _write(self, state: dict) -> None:
        self._save_json(self.root / state["id"] / "session.json", state)

    @staticmethod
    def _save_json(path: Path, value) -> None:
        # Replace in one step, so a crash can't leave half a file.
        temp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
        temp.write_text(json.dumps(value, indent=1), "utf-8")
        os.replace(temp, path)

    # Players

    def add_player(self, session_id: str, name: str, clip: bytes, kind: str) -> dict:
        with self._lock:
            players = self.get(session_id)["players"]
            players = [p for p in players if p["name"].lower() != name.lower()]
            file = f"player-{secrets.token_hex(4)}.{kind}"
            (self.folder(session_id) / file).write_bytes(clip)
            players.append({"name": name, "clip": file})
            return self.update(session_id, players=players)

    # Video chunks. A part is one unbroken recording. If the phone's camera is interrupted the
    # page starts a new part, because chunks from two recordings can't be joined.

    def save_chunk(self, session_id: str, part: int, index: int, kind: str, data: bytes) -> None:
        folder = self.folder(session_id) / "chunks" / f"{part:03d}"
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder / f"{index:06d}.{secrets.token_hex(4)}.tmp"
        temp.write_bytes(data)
        os.replace(temp, folder / f"{index:06d}.{kind}")

    def missing_chunks(self, session_id: str, counts: list[int]) -> list[tuple[int, int]]:
        folder = self.folder(session_id) / "chunks"
        missing = []
        for part, count in enumerate(counts):
            files = (folder / f"{part:03d}").glob("*")
            have = {int(f.stem) for f in files if f.suffix != ".tmp"}
            missing += [(part, index) for index in range(count) if index not in have]
        return missing

    def stitch(self, session_id: str) -> list[Path]:
        """Join each part's chunks into one video. Chunks are deleted once that has worked."""
        folder = self.folder(session_id)
        for part in sorted((folder / "chunks").glob("[0-9]*")):
            chunks = sorted(c for c in part.iterdir() if c.suffix != ".tmp")
            if not chunks:
                continue
            temp = folder / f"video-{part.name}.tmp"
            with temp.open("wb") as out:
                for chunk in chunks:
                    with chunk.open("rb") as f:
                        shutil.copyfileobj(f, out)
            os.replace(temp, folder / f"video-{part.name}{chunks[0].suffix}")
            shutil.rmtree(part)
        return sorted(p for p in folder.glob("video-*") if p.suffix != ".tmp")

    # Results

    def save_looks(self, session_id: str, looks: dict[int, Appearance]) -> None:
        folder = self.folder(session_id)
        (folder / "tracks").mkdir(exist_ok=True)
        seen = {t: a for t, a in looks.items() if a.total is not None}
        np.savez_compressed(
            folder / "looks.npz",
            track=np.array(list(seen), dtype=int),
            total=np.array([a.total for a in seen.values()]),
            count=np.array([a.count for a in seen.values()], dtype=int),
            first=np.array([a.first for a in seen.values()], dtype=float),
            last=np.array([a.last for a in seen.values()], dtype=float),
        )
        for track, look in seen.items():
            if look.thumbnail is not None:
                ok, jpg = cv2.imencode(".jpg", look.thumbnail)
                if ok:
                    (folder / "tracks" / f"{track}.jpg").write_bytes(jpg.tobytes())

    def load_looks(self, session_id: str) -> dict[int, Appearance]:
        with np.load(self.folder(session_id) / "looks.npz") as z:
            return {
                int(t): Appearance(total, int(count), float(first), float(last))
                for t, total, count, first, last in zip(
                    z["track"], z["total"], z["count"], z["first"], z["last"], strict=True
                )
            }

    def save_report(self, session_id: str, report: dict) -> None:
        self._save_json(self.folder(session_id) / "report.json", report)

    def report(self, session_id: str) -> dict | None:
        path = self.folder(session_id) / "report.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else None
