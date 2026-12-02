"""finalize: turn handovers, zero-length words and recovery of quiet speech the ASR missed.

Synthetic audio and fake names only; no model is loaded.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np

from steno import finalize as fz
from steno.asr import AsrResult
from steno.config import Config
from steno.profiles import ProfileStore
from steno.windows import Word

from .test_finalize import make_session
from .test_finalize_refined import add_windows, revise_lines, spoken

SR = 16000


def W(*items):
    return [Word(a, b, t) for a, b, t in items]


# --------------------------------------------------------------------------- 1. handovers


def test_partial_overlap_is_cut_at_the_midpoint_and_contained_turns_stay():
    got = fz.resolve_turn_overlaps([(55.47, 64.37, "A"), (62.31, 65.09, "B")])
    mid = (62.31 + 64.37) / 2
    assert got == [(55.47, mid, "A"), (mid, 65.09, "B")]
    inner = fz.resolve_turn_overlaps([(0.0, 10.0, "A"), (4.0, 5.0, "B")])
    assert inner == [(0.0, 10.0, "A"), (4.0, 5.0, "B")]  # an interjection is left alone
    same = fz.resolve_turn_overlaps([(0.0, 5.0, "A"), (4.0, 8.0, "A")])
    assert same == [(0.0, 5.0, "A"), (4.0, 8.0, "A")]  # one speaker: nothing to resolve
    assert fz.resolve_turn_overlaps([]) == []


def test_words_in_a_handover_overlap_follow_the_midpoint_not_the_earlier_turn():
    turns = {"mic": [(55.47, 64.37, "A"), (62.31, 65.09, "B")]}
    live = fz.Line(1, "mic", 61.0, 65.0, "x", "sv", W(
        (61.0, 61.5, "one"), (62.4, 62.9, "two"), (63.5, 64.0, "three"), (64.2, 64.9, "four")))
    out = fz.build_final_lines([live], turns)
    assert [(f.speaker_id, f.text) for f in out] == [("A", "one two"), ("B", "three four")]


def test_a_contained_interjection_wins_its_own_span():
    turns = {"mic": [(0.0, 10.0, "A"), (4.0, 5.0, "B")]}
    live = fz.Line(1, "mic", 3.0, 7.0, "x", "sv", W(
        (3.0, 3.8, "a"), (4.1, 4.9, "b"), (5.5, 6.0, "c")))
    out = fz.build_final_lines([live], turns)
    assert [(f.speaker_id, f.text) for f in out] == [("A", "a"), ("B", "b"), ("A", "c")]


# --------------------------------------------------------------------------- 2. short words


def test_a_zero_length_word_takes_the_speaker_of_the_word_before_it():
    turns = [(0.0, 5.0, "A"), (5.02, 10.0, "B")]
    ws = W((3.0, 3.5, "so"), (5.03, 5.03, "all."), (5.5, 6.0, "right"))  # 5.03 lies in B's turn
    got = fz.assign_line_words(ws, turns)
    assert [(sid, [w.text for w in g]) for sid, g in got] == [
        ("A", ["so", "all."]), ("B", ["right"])]


def test_a_zero_length_first_word_takes_the_next_word_and_a_lone_one_is_looked_up():
    turns = [(0.0, 5.0, "A"), (5.02, 10.0, "B")]
    first = W((4.99, 4.99, "uh"), (5.5, 6.0, "yes"))
    assert fz.assign_line_words(first, turns)[0][0] == "B"
    assert len(fz.assign_line_words(first, turns)) == 1
    lone = W((4.0, 4.0, "mm"))
    assert fz.assign_line_words(lone, turns) == [("A", lone)]


# --------------------------------------------------------------------------- 3. recovery


def test_sparse_stretches_need_turn_speech_with_too_few_words():
    turns = [(0.0, 8.0, "A"), (20.0, 21.0, "B")]
    busy = W(*[(i * 0.4, i * 0.4 + 0.3, "w") for i in range(20)])  # 0-8 s: plenty of words
    assert fz.find_sparse_stretches(turns, busy, 2.0, 0.5) == []
    assert fz.find_sparse_stretches(turns, busy[:1], 2.0, 0.5) == [(0.0, 8.0)]
    # a 1 s turn is below the minimum, and a word-poor second half is found alone
    half = W(*[(i * 0.4, i * 0.4 + 0.3, "w") for i in range(10)])
    assert fz.find_sparse_stretches(turns, half, 2.0, 0.5) == [(4.0, 8.0)]


def test_accept_recovered_guards():
    def res(text, lp=-0.4, ns=None, n=None):
        ws = [Word(i * 0.4, i * 0.4 + 0.3, t) for i, t in enumerate(text.split()[:n])]
        return AsrResult(text, "sv", ws, lp, ns)

    def ok(r, span=6.0):
        return fz.accept_recovered(r, span, max_compression=2.4, min_logprob=-1.0,
                                   nospeech_logprob=-0.7)

    assert ok(res("det här är en vanlig och helt rimlig mening"))
    assert not ok(AsrResult("", "sv", [], -0.1))
    assert not ok(res("tack tack tack tack tack tack tack tack tack tack"))  # loop
    assert not ok(res("en helt vanlig mening här", lp=-1.4))  # low confidence
    assert not ok(res("en helt vanlig mening här", lp=-0.9, ns=0.9))  # probably not speech
    assert ok(res("en helt vanlig mening här", lp=-0.3, ns=0.9))  # ... but confident text stays
    assert not ok(res("ord " * 60, lp=-0.2), span=2.0)  # an impossible word rate


def test_lift_level_amplifies_quiet_audio_but_never_attenuates():
    t = np.arange(8 * SR) / SR
    quiet = (0.002 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    lifted = fz.lift_level(quiet, 0.05, 30.0)
    assert np.sqrt(np.mean(lifted**2)) > 0.03 and np.abs(lifted).max() <= 1.0
    loud = (0.5 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    assert fz.lift_level(loud, 0.05, 30.0) is loud


class QuietSpeech:
    """Transcriber that answers with scripted text and records what level it was given."""

    name = "fake-quiet"

    def __init__(self, text="det här är en tyst röst som nu hörs tydligt", lp=-0.3, ns=None):
        self.text, self.lp, self.ns = text, lp, ns
        self.peaks: list[float] = []
        self.loaded = 0

    def load(self):
        self.loaded += 1

    def transcribe_detailed(self, audio, beam_size=None):
        self.peaks.append(float(np.abs(audio).max()))
        toks = self.text.split()
        ws = [Word(0.4 + i * 0.45, 0.4 + i * 0.45 + 0.35, t) for i, t in enumerate(toks)]
        return AsrResult(self.text, "sv", ws, self.lp, self.ns)


FAST = replace(Config(), post=replace(Config().post, asr_mode="refined", diarization="fast"))
QUIET_SPAN = (33.5, 40.5)  # voice 1 speaks here; the live pass and refine wrote no text


def quiet_session(tmp_path, *, with_audio=True):
    session = make_session(tmp_path)
    if not with_audio:
        (session / "audio-mic.flac").unlink()
    add_windows(session, [(0.5, 8.5, 0), (11.5, 18.5, 1), (21.5, 27.5, 0), (*QUIET_SPAN, 1)])
    first = "ny första raden med bättre ord"
    revise_lines(session, [
        (1, first, spoken(0.5, 8.5, *first.split())),
        (3, "tredje raden rättad", spoken(21.5, 27.5, "tredje", "raden", "rättad")),
    ])
    return session


def quiet_audio():
    audio = np.zeros(45 * SR, dtype=np.float32)
    a, b = int(33 * SR), int(41 * SR)
    t = np.arange(b - a) / SR
    audio[a:b] = 0.002 * np.sin(2 * np.pi * 180 * t)  # about -57 dBFS
    return audio


def recover_deps(transcriber, *, audio=True):
    def loader(path):
        assert audio, "no kept audio: nothing may be read"
        return quiet_audio()

    def factory():
        assert transcriber is not None, "no recovery without kept audio: no model either"
        return transcriber

    return fz.Deps(audio_loader=loader, transcriber_factory=factory)


def test_quiet_stretch_is_decoded_again_after_a_level_lift(tmp_path):
    session = quiet_session(tmp_path)
    fake = QuietSpeech()
    res = fz.finalize_session(session, FAST, ProfileStore(), deps=recover_deps(fake))
    assert res.recovery is not None and res.recovery.stretches == 1
    assert len(fake.peaks) == 1 and fake.peaks[0] > 0.03  # the clip was lifted from 0.002
    final = fz.read_final(session)
    new = [s for s in final if "tyst" in s.text.split()]
    assert len(new) == 1 and new[0].speaker == "Speaker 2"  # voice 1 = the second speaker
    assert 33.0 <= new[0].t_start and new[0].t_end <= 41.0
    assert [w[2] for w in new[0].words] == fake.text.split()
    assert [s.t_start for s in final] == sorted(s.t_start for s in final)
    meta = json.loads((session / "final.json").read_text(encoding="utf-8"))
    assert meta["recovered_stretches"] == 1
    assert meta["recovered_words"] == len(fake.text.split()) == res.recovery.words
    assert meta["recovery_note"] is None


def test_recovery_can_be_switched_off(tmp_path):
    session = quiet_session(tmp_path)
    cfg = replace(FAST, post=replace(FAST.post, recover=False))
    fake = QuietSpeech()
    res = fz.finalize_session(session, cfg, ProfileStore(), deps=recover_deps(fake))
    assert res.recovery is None and fake.peaks == []
    meta = json.loads((session / "final.json").read_text(encoding="utf-8"))
    assert meta["recovered_words"] is None


def test_no_kept_audio_means_no_recovery_and_a_note(tmp_path):
    session = quiet_session(tmp_path, with_audio=False)
    res = fz.finalize_session(session, FAST, ProfileStore(), deps=recover_deps(None, audio=False))
    assert res.recovery is not None and res.recovery.words == 0 and res.recovery.found >= 1
    meta = json.loads((session / "final.json").read_text(encoding="utf-8"))
    assert meta["recovered_stretches"] == 0 and meta["recovered_words"] == 0
    assert "no kept audio" in meta["recovery_note"]


def test_junk_from_the_re_decode_is_dropped(tmp_path):
    for fake in (
        QuietSpeech("tack tack tack tack tack tack tack tack tack tack tack"),  # a loop
        QuietSpeech("en helt vanlig men osäker mening", lp=-1.6),  # low confidence
        QuietSpeech("en helt vanlig men osäker mening", lp=-0.9, ns=0.95),  # not speech
    ):
        session = quiet_session(tmp_path / fake.text[:4] / str(fake.lp))
        res = fz.finalize_session(session, FAST, ProfileStore(), deps=recover_deps(fake))
        assert fake.peaks  # it was decoded ...
        assert res.recovery is not None and res.recovery.words == 0  # ... and rejected
        text = " ".join(s.text for s in fz.read_final(session))
        assert "tack tack" not in text and "osäker" not in text


def test_diarization_text_names_the_incremental_source(tmp_path):
    for source, expect in (("incremental", "diar.bin"), ("windows", "window embeddings")):
        res = fz.FinalizeResult(0, 0, diarization="fast", diar_source=source)
        fz._write_outputs(tmp_path, [], [], res, Config(), None, False)
        meta = json.loads((tmp_path / "final.json").read_text(encoding="utf-8"))
        assert expect in meta["diarization"] and "(fast)" in meta["diarization"]
