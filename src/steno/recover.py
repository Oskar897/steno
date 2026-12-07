"""Recover meetings that were interrupted: the computer died, the app was killed or crashed.

What a recording writes survives a crash: every transcript line is flushed when it is written,
revisions too, the window embeddings are rewritten in batches, and the kept audio is written as it
comes. Two things are missing afterwards:

- ``session.json`` has no ``ended_at``: the meeting looks as if it were still being recorded.
- ``audio-<stream>.flac`` has no final header: the FLAC header carries the number of samples,
  and libsndfile writes it only when the file is closed. Read from the start the frames decode
  fine, but the length is unknown and seeking fails, so ``soundfile.read`` cannot load the file.

``recover_session`` fixes both: it copies each damaged audio file frame by frame into a new,
complete file (replacing the old one only after the copy checks out), then writes ``ended_at``
(start + the end of the last line or of the audio, whichever is later) and ``recovered``. The
transcript is not touched. Afterwards the meeting is like any other finished one: finalize,
clean-up, summary and to-do work as usual.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from steno import transcript
from steno.transcript import META_NAME, atomic_write_text

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_BLOCK = 4096  # samples copied at a time: a read that hits the torn end loses at most this
_SANE_FRAMES = SAMPLE_RATE * 3600 * 48  # more than 48 h: the header was never finished


class RecoverError(RuntimeError):
    """A session that cannot be recovered."""


@dataclass
class AudioRepair:
    name: str
    seconds: float
    repaired: bool  # False: the file was complete already (or empty / unreadable, see note)
    note: str = ""


@dataclass
class RecoverReport:
    session: str
    ended_at: str
    lines: int
    audio: list[AudioRepair] = field(default_factory=list)

    def message(self) -> str:
        fixed = [a for a in self.audio if a.repaired]
        parts = [f"recovered the interrupted meeting {self.session}: {self.lines} lines"]
        if fixed:
            parts.append("repaired audio: " + ", ".join(
                f"{a.name} ({a.seconds / 60:.0f} min)" for a in fixed))
        parts += [f"{a.name}: {a.note}" for a in self.audio if a.note]
        return "; ".join(parts)


IDLE_S = 120.0  # a recording writes audio all the time: this long without a change, it is over


def last_write(session_dir: Path) -> float:
    """mtime of the newest file in the session directory (0 when there is none)."""
    times = [p.stat().st_mtime for p in Path(session_dir).iterdir() if p.is_file()]
    return max(times, default=0.0)


def interrupted_sessions(root: Path | None = None, active: str | None = None, *,
                         idle_s: float = IDLE_S, now: float | None = None) -> list[Path]:
    """Sessions without ``ended_at`` that nobody records any more: not ``active`` (this app's
    recording) and no file written for ``idle_s`` (another process, e.g. ``steno record``, keeps
    writing its audio and transcript)."""
    import time

    now = time.time() if now is None else now
    return [info.dir for info in transcript.list_sessions(root)
            if info.ended_at is None and info.id != active and info.started_at
            and now - last_write(info.dir) >= idle_s]


def _soundfile():
    try:
        import soundfile
    except ImportError as exc:  # pragma: no cover - the audio extra is installed with the app
        raise RecoverError("Recovering audio needs the 'audio' extra (soundfile)") from exc
    return soundfile


def audio_complete(path: Path) -> bool:
    """True when ``path`` has a finished header (its length is known and plausible)."""
    sf = _soundfile()
    try:
        info = sf.info(str(path))
    except RuntimeError:
        return False
    return 0 <= info.frames <= _SANE_FRAMES


def repair_flac(path: Path) -> AudioRepair:
    """Copy the frames of an unfinished FLAC file into a complete one, in place.

    The copy is written next to the file and swapped in only when it decodes to exactly the
    samples that were read, so the original stays untouched if anything goes wrong.
    """
    sf = _soundfile()
    path = Path(path)
    if audio_complete(path):
        info = sf.info(str(path))
        return AudioRepair(path.name, info.frames / max(info.samplerate, 1), False)
    tmp = path.with_name(path.name + ".recover.tmp")
    count = 0
    try:
        with sf.SoundFile(str(path)) as src:
            if src.samplerate != SAMPLE_RATE or src.channels != 1:
                return AudioRepair(path.name, 0.0, False, "unexpected format, left as it is")
            with sf.SoundFile(str(tmp), mode="w", samplerate=SAMPLE_RATE, channels=1,
                              format="FLAC", subtype="PCM_16") as dst:
                while True:
                    try:
                        block = src.read(_BLOCK, dtype="int16")
                    except RuntimeError:  # the end of what was written: no more frames
                        break
                    if not len(block):
                        break
                    dst.write(block)
                    count += len(block)
                    if len(block) < _BLOCK:
                        break
    except RuntimeError as exc:
        tmp.unlink(missing_ok=True)
        return AudioRepair(path.name, 0.0, False, f"could not be read ({exc})")
    if count == 0:
        tmp.unlink(missing_ok=True)
        return AudioRepair(path.name, 0.0, False, "no audio in it, left as it is")
    try:
        ok = sf.info(str(tmp)).frames == count
    except RuntimeError:
        ok = False
    if not ok:
        tmp.unlink(missing_ok=True)
        return AudioRepair(path.name, 0.0, False, "the repaired copy did not check out")
    os.replace(tmp, path)
    log.info("Repaired %s: %.0f s of audio", path, count / SAMPLE_RATE)
    return AudioRepair(path.name, count / SAMPLE_RATE, True)


def recover_session(session_dir: Path) -> RecoverReport:
    """Make an interrupted session a finished one (see the module docstring). Idempotent: a
    session that has ``ended_at`` is left alone and reported as it is."""
    session_dir = Path(session_dir)
    meta_path = session_dir / META_NAME
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RecoverError(f"{session_dir.name}: no readable {META_NAME}") from exc
    if not isinstance(meta, dict) or not meta.get("started_at"):
        raise RecoverError(f"{session_dir.name}: {META_NAME} has no start time")
    lines = transcript.read_segments(session_dir)
    if meta.get("ended_at"):
        return RecoverReport(session_dir.name, str(meta["ended_at"]), len(lines))
    audio = [repair_flac(p) for p in sorted(session_dir.glob("audio-*.flac"))]
    end_s = max([s.t_end for s in lines] + [a.seconds for a in audio] + [0.0])
    try:
        started = datetime.fromisoformat(str(meta["started_at"]))
    except ValueError as exc:
        raise RecoverError(f"{session_dir.name}: bad start time") from exc
    ended = (started + timedelta(seconds=end_s)).isoformat(timespec="seconds")
    meta["ended_at"] = ended
    meta["segments"] = max((s.seq for s in lines), default=0)
    meta["recovered"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
    for leftover in session_dir.glob("*.tmp"):  # half-written swaps of the crashed run
        leftover.unlink(missing_ok=True)
    report = RecoverReport(session_dir.name, ended, len(lines), audio)
    log.info("%s", report.message())
    return report
