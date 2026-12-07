"""Recovering meetings a crash left unfinished (synthetic tones and fake lines only)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

import numpy as np
import pytest
import soundfile as sf

from steno import recover, transcript
from steno.transcript import SessionWriter

RATE = 16000


def tone(seconds: float) -> np.ndarray:
    return (0.3 * np.sin(np.arange(int(seconds * RATE)) * 0.05)).astype(np.float32)


def torn_flac(path, seconds=30.0, cut=777):
    """A FLAC file as a crash leaves it: no length in the header, the last frame cut off."""
    x = tone(seconds)
    sf.write(str(path), x, RATE, format="FLAC", subtype="PCM_16")
    b = bytearray(path.read_bytes())
    off = 8  # "fLaC" + the STREAMINFO block header
    b[off + 13] &= 0xF0  # total samples (36 bits) = 0: unknown
    b[off + 14:off + 18] = bytes(4)
    b[off + 18:off + 34] = bytes(16)  # no MD5 either
    path.write_bytes(bytes(b[:len(b) - cut]))
    return x


def crashed_session(seconds=30.0):
    """A session that was never closed, with torn audio and a few lines."""
    writer = SessionWriter.create(model="fake-asr", sources=["mic"],
                                  now=datetime.fromisoformat("2026-01-01T10:00:00"))
    for i, (t0, t1) in enumerate([(1.0, 5.0), (6.0, 12.5), (13.0, 20.0)]):
        writer.append(t_start=t0, t_end=t1, source="mic", speaker="Speaker 1", text=f"line {i}",
                      lang="sv", speaker_id="S1", provisional=True)
    writer._jsonl.close()  # the process died: nothing else is written
    writer._md.close()
    x = torn_flac(writer.dir / "audio-mic.flac", seconds)
    return writer.dir, x


def age(session_dir, seconds=600):
    old = time.time() - seconds
    for p in session_dir.iterdir():
        if p.is_file():
            os.utime(p, (old, old))


def test_a_torn_flac_is_copied_into_a_complete_file():
    d, x = crashed_session()
    path = d / "audio-mic.flac"
    assert not recover.audio_complete(path)
    with pytest.raises((RuntimeError, ValueError)):
        sf.read(str(path))  # what finalize does: it cannot load the file
    rep = recover.repair_flac(path)
    assert rep.repaired and 29.0 < rep.seconds < 30.0  # at most the torn tail is lost
    y, rate = sf.read(str(path), dtype="float32")
    assert rate == RATE and len(y) == round(rep.seconds * RATE)
    assert np.abs(y - x[:len(y)]).max() < 1e-4  # the same samples (16-bit)
    assert recover.audio_complete(path)
    assert not recover.repair_flac(path).repaired  # a complete file is left alone
    assert not list(d.glob("*.tmp"))


def test_a_file_without_any_audio_is_left_as_it_is(tmp_path):
    path = tmp_path / "audio-mic.flac"
    path.write_bytes(b"fLaC" + bytes(10))
    before = path.read_bytes()
    rep = recover.repair_flac(path)
    assert not rep.repaired and rep.note
    assert path.read_bytes() == before


def test_recover_session_closes_it_and_only_once():
    d, _ = crashed_session()
    assert transcript.load_session_info(d).ended_at is None
    rep = recover.recover_session(d)
    meta = json.loads((d / "session.json").read_text(encoding="utf-8"))
    # ended = start + the later of the last line (20 s) and the audio (~29.4 s)
    assert meta["ended_at"] == "2026-01-01T10:00:29"
    assert meta["segments"] == 3 and meta["recovered"]
    assert rep.lines == 3 and [a.repaired for a in rep.audio] == [True]
    assert "audio-mic.flac" in rep.message()
    assert len(transcript.read_segments(d)) == 3  # the transcript is untouched
    again = recover.recover_session(d)
    assert again.audio == [] and again.ended_at == meta["ended_at"]


def test_only_sessions_nobody_writes_any_more_count_as_interrupted():
    d, _ = crashed_session()
    root = d.parent
    assert d not in recover.interrupted_sessions(root)  # just written: maybe still recording
    age(d)
    assert d in recover.interrupted_sessions(root)
    assert d not in recover.interrupted_sessions(root, active=d.name)
    recover.recover_session(d)
    assert d not in recover.interrupted_sessions(root)


def test_the_app_recovers_at_start_and_runs_the_after_meeting_chain(make_ui):
    d, _ = crashed_session()
    age(d)
    server, c = make_ui()
    app = server.app
    calls = []
    app._after_recording = lambda sid, keep, auto_title=False: calls.append((sid, keep))
    assert app.recover_interrupted() == [d.name]
    assert calls == [(d.name, True)]
    assert c.get(f"/api/sessions/{d.name}")[1]["ended_at"] == "2026-01-01T10:00:29"
    assert app.recover_interrupted() == []


from .test_ui import make_ui  # noqa: E402  (fixture)

__all__ = ["make_ui"]
