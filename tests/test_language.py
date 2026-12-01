"""Meeting language: the timeline, the router, live/refine/finalize routing, the engine switch."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from steno import finalize as fz
from steno import transcript
from steno.asr import LongSegment, pick_sv_en
from steno.audio import ArraySource
from steno.config import Config, ConfigError, config_from_dict
from steno.engine import Engine
from steno.language import (
    LanguageRouter,
    LanguageTimeline,
    check_mode,
    create_live,
    create_router,
    mode_of,
)
from steno.refine import Refiner, create_refine_models
from steno.windows import Word

from .synth import EnergyVad, FakeAsr, silence, timeline, tone
from .test_ui import burst_audio, fake_engine_factory, make_session, make_ui, wait_for

__all__ = ["make_ui"]  # fixture re-export

SR = 16000


# --------------------------------------------------------------------------- fakes


class FakeModel:
    """A speech model that answers with its own name; loud audio "is" English for detection."""

    def __init__(self, name: str, lang: str):
        self.name = name
        self.lang = lang
        self.loaded = False
        self.load_calls = 0
        self.calls: list[dict] = []
        self.release = threading.Event()  # tests can hold load() back
        self.release.set()

    def load(self):
        self.release.wait(5)
        self.load_calls += 1
        self.loaded = True

    def detect_language(self, audio):
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        return {"en": 0.9, "sv": 0.05} if rms > 0.2 else {"sv": 0.9, "en": 0.05}

    def transcribe(self, audio):
        self.calls.append({"kind": "live", "seconds": len(audio) / SR})
        return self.name, self.lang

    def transcribe_longform(self, audio, *, batch_size=4, beam_size=None, progress=None,
                            detect_english=False):
        total = len(audio) / SR
        self.calls.append({"kind": "long", "seconds": total, "detect_english": detect_english})
        if progress:
            progress(total, total)
        seg = LongSegment(0.5, total - 0.5, self.name, [Word(0.5, total - 0.5, self.name)], -0.2)
        return [seg], self.lang


def make_router(initial="sv", changes=()):
    tl = LanguageTimeline(initial)
    for t, mode in changes:
        tl.add(t, mode)
    sv, en = FakeModel("kb", "sv"), FakeModel("whisper-en", "en")
    return LanguageRouter(tl, lambda: sv, lambda: en), tl, sv, en


# --------------------------------------------------------------------------- timeline


def test_timeline_modes_changes_and_spans():
    tl = LanguageTimeline("sv")
    assert tl.current == "sv" and tl.mode_at(100) == "sv"
    assert tl.add(10.0, "en") is True
    assert tl.add(12.0, "en") is False  # already English: nothing recorded
    assert tl.add(25.0, "auto") is True
    assert tl.changes == [(10.0, "en"), (25.0, "auto")]
    assert [tl.mode_at(t) for t in (0, 9.99, 10, 24.9, 25, 99)] == [
        "sv", "sv", "en", "en", "auto", "auto"]
    assert tl.current == "auto"
    assert tl.spans(5, 30) == [(5, 10, "sv"), (10, 25, "en"), (25, 30, "auto")]
    assert tl.spans(12, 20) == [(12, 20, "en")]
    assert tl.spans(3, 3) == []
    assert tl.add(20.0, "sv") and tl.changes[-1][0] == 25.0  # never before the previous change


def test_timeline_meta_round_trip_and_bad_values():
    tl = LanguageTimeline("en")
    tl.add(4.5, "auto")
    meta = tl.as_meta()
    assert meta == {"language": "en", "language_changes": [{"t": 4.5, "language": "auto"}]}
    back = LanguageTimeline.from_meta(json.loads(json.dumps(meta)))
    assert back.initial == "en" and back.changes == [(4.5, "auto")]
    old = LanguageTimeline.from_meta({"language": "de"})  # a legacy two-letter code
    assert old.initial == "sv" and old.changes == []
    assert LanguageTimeline.from_meta({}).initial == "sv"
    junk = LanguageTimeline.from_meta({"language": "sv", "language_changes": [
        {"t": "x", "language": "en"}, {"t": 1, "language": "fr"}, "no",
        {"t": 2, "language": "en"}]})
    assert junk.changes == [(2.0, "en")]


def test_mode_validation():
    assert mode_of("auto") == "auto" and mode_of("de") is None and mode_of(None) is None
    assert check_mode("en") == "en"
    with pytest.raises(ValueError):
        check_mode("sw")
    with pytest.raises(ValueError):
        LanguageTimeline().add(1.0, "xx")


def test_pick_sv_en_counts_the_nordic_languages_for_swedish():
    assert pick_sv_en({"en": 0.95, "sv": 0.02}) == ("en", 0.95)
    assert pick_sv_en({"sv": 0.2, "no": 0.3, "da": 0.15, "en": 0.3})[0] == "sv"  # nordic > en
    assert pick_sv_en({"en": 0.4, "de": 0.5})[0] == "sv"  # English must be likely too
    assert pick_sv_en({})[0] == "sv"


# --------------------------------------------------------------------------- router: live


def test_router_loads_only_what_the_mode_needs_and_the_second_model_lazily():
    router, tl, sv, en = make_router("sv")
    router.load()
    assert sv.loaded and not en.loaded  # an English model is never loaded for a Swedish meeting
    assert router.name == "kb"
    tl.add(5.0, "en")
    assert router.transcribe_detailed(np.zeros(SR, np.float32), at=6.0).text == "whisper-en"
    assert en.loaded and en.load_calls == 1  # loaded on first use
    router.prepare("auto")
    assert sv.load_calls == 1 and en.load_calls == 1  # nothing is loaded twice


def test_router_uses_the_mode_that_was_active_when_the_utterance_was_spoken():
    router, tl, sv, en = make_router("sv", [(10.0, "en"), (20.0, "sv")])
    audio = np.zeros(SR, np.float32)
    got = [router.transcribe_detailed(audio, at=t).text for t in (1.0, 12.0, 25.0)]
    assert got == ["kb", "whisper-en", "kb"]
    assert router.transcribe_detailed(audio).text == "kb"  # no time: the current mode


def test_router_auto_detects_per_utterance_and_short_ones_keep_the_last_language():
    router, tl, sv, en = make_router("auto")
    quiet, loud = tone(2.0, 0.05), tone(2.0, 0.5)
    short = tone(0.5, 0.5)  # too short to detect: it keeps the language before it
    texts = [router.transcribe_detailed(a).text for a in (quiet, short, loud, short, quiet)]
    assert texts == ["kb", "kb", "whisper-en", "whisper-en", "kb"]


def test_router_loading_flag_and_blocking_while_a_model_loads():
    router, tl, sv, en = make_router("sv")
    router.load()
    en.release.clear()
    t = threading.Thread(target=router.prepare, args=("en",))
    t.start()
    deadline = time.monotonic() + 5
    while not router.loading and time.monotonic() < deadline:
        time.sleep(0.01)
    assert router.loading
    assert router.transcribe_detailed(np.zeros(SR, np.float32), at=0.0).text == "kb"  # not blocked
    en.release.set()
    t.join(5)
    assert not router.loading and en.loaded


# --------------------------------------------------------------------------- router: long audio


def test_longform_decodes_each_time_range_with_its_language_and_shifts_the_times():
    router, tl, sv, en = make_router("sv", [(10.0, "en")])
    audio = np.zeros(20 * SR, np.float32)
    # the audio starts at session time 5: [5, 10) is Swedish, [10, 25) English
    segs, lang = router.transcribe_longform(audio, start_s=5.0, detect_english=True)
    assert [(s.text, round(s.start, 1), round(s.end, 1)) for s in segs] == [
        ("kb", 0.5, 4.5), ("whisper-en", 5.5, 19.5)]  # relative to the start of the audio
    assert segs[1].words[0].start == pytest.approx(5.5)
    assert [c["seconds"] for c in sv.calls] == [5.0] and [c["seconds"] for c in en.calls] == [15.0]
    assert sv.calls[0]["detect_english"] and not en.calls[0]["detect_english"]
    assert lang == "en"  # the language that covers most of the audio


def test_longform_auto_detects_30_second_chunks_and_merges_neighbours():
    router, tl, sv, en = make_router("auto")
    audio = np.concatenate([
        tone(30, 0.05), tone(30, 0.05),  # two Swedish chunks
        tone(30, 0.5),  # English
        silence(30),  # quiet: joins the language before it
        tone(10, 0.05),  # Swedish again
    ])
    segs, _ = router.transcribe_longform(audio)
    assert [c["seconds"] for c in sv.calls] == [60.0, 10.0]
    assert [c["seconds"] for c in en.calls] == [60.0]
    assert [s.text for s in segs] == ["kb", "whisper-en", "kb"]
    assert segs[1].start == pytest.approx(60.5)


def test_longform_progress_covers_the_whole_audio():
    router, tl, sv, en = make_router("sv", [(10.0, "en")])
    seen = []
    router.transcribe_longform(np.zeros(20 * SR, np.float32),
                               progress=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (20.0, 20.0) and all(t == 20.0 for _, t in seen)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)


# --------------------------------------------------------------------------- factories / config


def test_create_live_makes_a_router_for_modes_and_a_plain_model_for_a_legacy_code():
    cfg = Config()
    router, tl = create_live(replace(cfg.asr, language="auto"))
    assert isinstance(router, LanguageRouter) and tl is router.timeline and tl.current == "auto"
    sv, en = router._instance("sv"), router._instance("en")
    assert sv._model_id == cfg.asr.model and sv._language == "sv" and sv._prompt
    assert en._model_id == cfg.asr.english_model == "Systran/faster-whisper-small"
    assert en._language == "en" and en._prompt is None  # no Swedish prompt for English
    plain, none = create_live(replace(cfg.asr, language="de"))
    assert none is None and plain._language == "de"


def test_refine_models_follow_the_language_modes_and_the_shared_timeline():
    cfg = Config()
    tl = LanguageTimeline("en")
    models = create_refine_models(cfg, tl)
    tr = models.transcriber
    assert isinstance(tr, LanguageRouter) and tr.timeline is tl
    assert tr._instance("en")._model_id == cfg.refine.english_model
    assert cfg.refine.english_model == "Systran/faster-whisper-medium"
    assert tr._instance("sv")._model_id == cfg.refine.model
    fb = models.fallback()
    assert fb._instance("sv")._model_id == cfg.refine.fallback_model
    assert fb._instance("en")._model_id == cfg.asr.english_model  # the live English model


def test_language_config_keys_validate_and_have_defaults():
    cfg = Config()
    assert cfg.refine.stop_budget_s == 0.0  # no budget: stop always refines with the main model
    assert cfg.asr.english_model and cfg.refine.english_model and cfg.post.english_model
    got = config_from_dict({"asr": {"english_model": "x/y"}, "refine": {"english_model": "x/z"}})
    assert got.asr.english_model == "x/y" and got.refine.english_model == "x/z"
    with pytest.raises(ConfigError):
        config_from_dict({"asr": {"language": "english"}})


# --------------------------------------------------------------------------- engine


def engine_with_router(tmp_path, initial="sv", changes=(), audio=None, **kw):
    router, tl, sv, en = make_router(initial, changes)
    audio = audio if audio is not None else np.concatenate([
        timeline((1, 2.5, 0.3), (4, 5.5, 0.3), (7, 8.5, 0.3), (10, 11.5, 0.3)), silence(1.5)])
    cfg = replace(Config(), refine=replace(Config().refine, enabled=False, diarize=False))
    engine = Engine(cfg, router, [ArraySource("mic", audio)], vad_factory=EnergyVad,
                    sessions_root=tmp_path, timeline=tl, **kw)
    return engine, router, tl, sv, en


def test_engine_transcribes_each_line_in_the_language_of_its_time(tmp_path):
    engine, router, tl, sv, en = engine_with_router(tmp_path, "sv", [(6.0, "en")])
    engine.start()
    assert engine.wait(timeout=30)
    engine.stop()
    segs = transcript.read_segments(engine.session_dir)
    assert [s.text for s in segs] == ["kb", "kb", "whisper-en", "whisper-en"]
    assert [s.lang for s in segs] == ["sv", "sv", "en", "en"]
    meta = json.loads((engine.session_dir / "session.json").read_text(encoding="utf-8"))
    assert meta["language"] == "sv"
    assert meta["language_changes"] == [{"t": 6.0, "language": "en"}]


def test_engine_stores_the_starting_mode_even_without_changes(tmp_path):
    engine, *_ = engine_with_router(tmp_path, "en")
    engine.start()
    assert engine.wait(timeout=30)
    engine.stop()
    meta = json.loads((engine.session_dir / "session.json").read_text(encoding="utf-8"))
    assert meta["language"] == "en" and meta["language_changes"] == []


def test_set_language_records_the_change_loads_the_model_and_validates(tmp_path):
    engine, router, tl, sv, en = engine_with_router(
        tmp_path, "sv", audio=np.concatenate([silence(30)]))
    engine.start()
    assert engine.language == "sv" and engine.can_switch_language
    with pytest.raises(ValueError):
        engine.set_language("klingon")
    assert engine.set_language("sv") is False  # no change, nothing recorded
    assert engine.set_language("en") is True
    deadline = time.monotonic() + 5
    while not en.loaded and time.monotonic() < deadline:
        time.sleep(0.02)
    assert en.loaded and engine.language == "en"  # loaded in the background
    on_disk = json.loads((engine.session_dir / "session.json").read_text(encoding="utf-8"))
    assert on_disk["language_changes"][0]["language"] == "en"  # saved at once, not at the end
    assert tl.changes[0][1] == "en"
    engine.stop(drain=False)


def test_a_single_language_transcriber_cannot_switch(tmp_path):
    cfg = replace(Config(), refine=replace(Config().refine, enabled=False, diarize=False))
    engine = Engine(cfg, FakeAsr(), [ArraySource("mic", silence(5))], vad_factory=EnergyVad,
                    sessions_root=tmp_path)
    engine.start()
    assert not engine.can_switch_language
    with pytest.raises(ValueError):
        engine.set_language("en")
    engine.stop(drain=False)


def test_finishing_progress_is_none_until_stop(tmp_path):
    engine, *_ = engine_with_router(tmp_path)
    assert engine.finishing() is None


# --------------------------------------------------------------------------- refine


def refine_cfg(**kw):
    return replace(Config().refine, window_speech_s=100.0, batch_size=2, **kw)


def run_refiner(router, lines, audio, **kw):
    out = []

    def emit(items, model):
        out.extend(items)

    checked = []
    r = Refiner(refine_cfg(**kw), router, emit, on_checked=checked.append)
    r.load()
    for i in range(0, len(audio), 1600):
        r.feed("mic", audio[i : i + 1600], 0.0)
    for seq, t0, t1 in lines:
        from steno.transcript import Segment

        r.note_line(Segment(seq, t0, t1, "2026-01-01T10:00:00", "mic", "Me", "draft words", "sv"))
    r._flushing = True
    job = r._next_job()
    r._run(job)
    return r, out, checked


def test_refiner_decodes_a_window_by_the_timeline_at_its_session_time():
    router, tl, sv, en = make_router("sv", [(5.0, "en")])
    audio = np.concatenate([timeline((1, 2.5, 0.3), (7, 8.5, 0.3)), silence(1.0)])
    r, out, checked = run_refiner(router, [(1, 1.0, 2.5), (2, 7.0, 8.5)], audio)
    # one window, cut at the change: [~0.5, 5) Swedish and [5, ~9) English, each by its model
    assert len(sv.calls) == 1 and len(en.calls) == 1
    assert sv.calls[0]["detect_english"] and not en.calls[0]["detect_english"]
    assert checked == [[1, 2]]  # every line of the window is reported, changed or not


def test_refiner_reports_lines_whose_text_stayed_as_checked():
    from steno.transcript import Segment

    class Same(FakeModel):
        def transcribe_longform(self, audio, **kw):
            words = [Word(0.6, 1.2, "draft"), Word(1.2, 1.8, "words"), Word(1.8, 2.4, "here")]
            return [LongSegment(0.5, 2.5, "draft words here", words, -0.1)], "sv"

    tl = LanguageTimeline("sv")
    sv, en = Same("kb", "sv"), FakeModel("e", "en")
    router = LanguageRouter(tl, lambda: sv, lambda: en)
    checked, emitted = [], []
    r = Refiner(refine_cfg(), router, lambda items, m: emitted.extend(items),
                on_checked=checked.append)
    r.load()
    audio = np.concatenate([timeline((1, 2.5, 0.3)), silence(1.0)])
    for i in range(0, len(audio), 1600):
        r.feed("mic", audio[i : i + 1600], 0.0)
    r.note_line(Segment(1, 1.0, 2.5, "2026-01-01T10:00:00", "mic", "Me", "draft words here", "sv"))
    r._flushing = True
    r._run(r._next_job())
    assert emitted == [] and checked == [[1]]  # unchanged text: no revision, but it was refined


# --------------------------------------------------------------------------- finalize


def test_longform_lines_gives_a_language_router_the_session_start_of_the_stream():
    class Spy:
        routes_language = True

        def __init__(self):
            self.calls = []

        def transcribe_longform(self, audio, *, batch_size, beam_size, progress, start_s,
                                **kw):
            self.calls.append(start_s)
            return [], "sv"

    live = [fz.Line(1, "mic", 2.0, 4.0, "x", "sv")]
    spy = Spy()
    fz.longform_lines({"mic": silence(6)}, {"mic": 3.25}, live, spy, batch_size=4, beam_size=1)
    assert spy.calls == [3.25]


def test_finalize_builds_a_router_from_the_session_language_and_a_legacy_backend_for_codes():
    cfg = Config()
    tl = LanguageTimeline.from_meta({"language": "en", "language_changes": [
        {"t": 30, "language": "auto"}]})
    assert tl.initial == "en" and tl.current == "auto"
    router = fz._default_transcriber(cfg, tl, {"language": "en"}, longform=True)()
    assert isinstance(router, LanguageRouter)
    assert router._instance("en")._model_id == cfg.post.english_model
    assert router._instance("sv")._model_id == cfg.post.asr_model
    legacy = fz._default_transcriber(cfg, tl, {"language": "de"})()
    assert legacy._language == "de" and not isinstance(legacy, LanguageRouter)


def test_create_router_never_loads_anything():
    router = create_router(Config().asr, LanguageTimeline("auto"), sv_model="a/b", en_model="c/d")
    assert router._instance("sv")._model is None and router._instance("en")._model is None


# --------------------------------------------------------------------------- UI API


def router_engine_factory(audio, record):
    """A fake engine whose live transcriber routes by language (fake models)."""
    def factory(cfg, keep_audio, mic, loopback):
        router, tl, sv, en = make_router(mode_of(cfg.asr.language) or "sv")
        record.append({"language": cfg.asr.language, "router": router, "sv": sv, "en": en})
        ecfg = replace(cfg, refine=replace(cfg.refine, enabled=False, diarize=False))
        return Engine(ecfg, router, [ArraySource("mic", audio, realtime=True)],
                      vad_factory=EnergyVad, timeline=tl)

    return factory


def test_record_start_validates_the_language_and_the_dock_can_switch_it(make_ui):
    record: list[dict] = []
    audio = np.concatenate([timeline((0.5, 1.5, 0.3)), silence(20)])
    _, c = make_ui(engine_factory=router_engine_factory(audio, record))
    assert c.post("/api/record/start", {"language": "klingon"})[0] == 400
    assert c.post("/api/record/start", {"language": 3})[0] == 400
    assert c.post("/api/record/language", {"language": "en"})[0] == 409  # not recording
    assert c.post("/api/record/language", {"language": "klingon"})[0] == 400
    status, res = c.post("/api/record/start", {"mic": True, "loopback": False, "language": "auto"})
    assert status == 200 and res["recorder"]["language"] == "auto"
    wait_for(lambda: c.get("/api/status")[1]["recorder"]["state"] == "recording")
    assert record[0]["language"] == "auto"  # the engine was built for this meeting's language
    sid = c.get("/api/status")[1]["recorder"]["session"]
    assert c.get(f"/api/sessions/{sid}")[1]["language"] == {
        "start": "auto", "current": "auto", "changes": []}

    status, res = c.post("/api/record/language", {"language": "en"})
    assert status == 200 and res["recorder"]["language"] == "en"
    assert c.post("/api/record/language", {"language": "en"})[0] == 200  # same again: fine
    wait_for(lambda: record[0]["en"].loaded)
    wait_for(lambda: not c.get("/api/status")[1]["recorder"]["language_loading"])
    info = c.get(f"/api/sessions/{sid}")[1]["language"]
    assert info["start"] == "auto" and info["current"] == "en"
    assert [ch["language"] for ch in info["changes"]] == ["en"] and info["changes"][0]["t"] >= 0
    assert c.get("/api/status")[1]["recorder"]["finishing"] is None  # only while stopping

    assert c.post("/api/record/stop")[0] == 200
    wait_for(lambda: c.get("/api/status")[1]["recorder"]["state"] == "idle")
    final = c.get(f"/api/sessions/{sid}")[1]["language"]
    assert final["current"] == "en" and final["start"] == "auto"  # kept in session.json


def test_the_default_language_comes_from_the_config_and_is_a_valid_mode(make_ui):
    _, c = make_ui(engine_factory=fake_engine_factory(silence(2)))
    cfgs = c.get("/api/status")[1]["config"]
    assert cfgs["default_language"] == "sv"
    assert [m["id"] for m in cfgs["languages"]] == ["sv", "en", "auto"]
    assert c.get("/api/status")[1]["recorder"]["language"] == "sv"


def test_a_meeting_whose_model_cannot_switch_says_so(make_ui):
    _, c = make_ui(engine_factory=fake_engine_factory(burst_audio()))
    c.post("/api/record/start", {"mic": True, "loopback": False})
    wait_for(lambda: c.get("/api/status")[1]["recorder"]["state"] == "recording")
    status, res = c.post("/api/record/language", {"language": "en"})
    assert status == 409 and "cannot switch" in res["error"]
    c.post("/api/record/stop")


def test_session_lines_say_whether_the_refine_pass_has_been_through_them(make_ui):
    session = make_session("2026-01-01T10:00:00", [(0.0, 2.0, "Anna", None, "hej")])
    _, c = make_ui()
    seg = c.get(f"/api/sessions/{session.dir.name}")[1]["segments"][0]
    assert seg["refined"] is False


def test_lines_the_refine_pass_went_through_are_marked_while_recording(make_ui):
    server, c = make_ui(engine_factory=fake_engine_factory(burst_audio()))
    c.post("/api/record/start", {"mic": True, "loopback": False})
    sid = wait_for(lambda: c.get("/api/status")[1]["recorder"]["session"])
    wait_for(lambda: c.get(f"/api/sessions/{sid}")[1]["segments"])
    segs = c.get(f"/api/sessions/{sid}")[1]["segments"]
    assert segs[0]["refined"] is False  # a draft
    q = server.app.bus.subscribe()
    server.app.recorder._on_refined([segs[0]["seq"]])  # the refine pass saw it, text unchanged
    segs = c.get(f"/api/sessions/{sid}")[1]["segments"]
    assert segs[0]["refined"] is True
    seen = []
    while not q.empty():
        seen.append(q.get_nowait())
    assert ("refined", {"session": sid, "seqs": [segs[0]["seq"]]}) in seen  # the page hears it
    server.app.bus.unsubscribe(q)
    c.post("/api/record/stop")
    wait_for(lambda: c.get("/api/status")[1]["recorder"]["state"] == "idle")
