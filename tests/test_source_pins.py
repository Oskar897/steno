"""One person per audio source (``participants.json`` ``sources``): a stream that holds only one
person, e.g. a two-person call (fake names, synthetic tones and random vectors only)."""

from __future__ import annotations

from datetime import datetime

from steno import labels, participants, transcript
from steno.labels import SessionLabels
from steno.speakers import SpeakerTracker
from steno.transcript import SessionWriter

from .synth import FakeEmbedder
from .test_speakers import tones, turn_cfg
from .test_ui import fake_person, make_ui

__all__ = ["make_ui"]  # fixture re-export


def call_session(lines=None):
    """A finished two-stream session: (t_start, t_end, source, speaker, speaker_id)."""
    writer = SessionWriter.create(model="fake-asr", sources=["mic", "loopback"],
                                  now=datetime.fromisoformat("2026-01-01T10:00:00"))
    for t0, t1, src, speaker, sid in lines or [
        (0.0, 3.0, "mic", "Bob", "P:1a2b3c4d"),
        (3.5, 6.0, "loopback", "Speaker 1", "S1"),
        (6.5, 8.0, "loopback", "Bob", "P:1a2b3c4d"),  # the recognition got this one wrong
        (8.5, 9.0, "mic", "Speaker 2", "S2"),
    ]:
        writer.append(t_start=t0, t_end=t1, source=src, speaker=speaker, text="words", lang="sv",
                      speaker_id=sid, provisional=sid.startswith("S"))
    writer.close()
    return writer.dir


def test_sources_round_trip_and_bad_entries_are_dropped(tmp_path):
    p = participants.update(tmp_path, sources={
        "loopback": {"name": "Dana"}, "mic": {"name": "Bob", "profile_id": "1a2b3c4d"},
        "Bad Source": {"name": "X"}, "x": {"name": ""}})
    assert p.source_map() == {"loopback": {"name": "Dana"},
                              "mic": {"name": "Bob", "profile_id": "1a2b3c4d"}}
    assert participants.read(tmp_path).to_json()["sources"]["loopback"] == {"name": "Dana"}
    p = participants.update(tmp_path, sources={"mic": None}, count=2)
    assert p.source_map() == {"loopback": {"name": "Dana"}} and p.count == 2
    assert "sources" not in participants.update(tmp_path, sources={"loopback": None}).to_json()


def test_every_line_of_a_pinned_stream_is_that_person_and_a_correction_still_wins():
    d = call_session()
    participants.update(d, sources={"loopback": {"name": "Dana"},
                                    "mic": {"name": "Bob", "profile_id": "1a2b3c4d"}})
    segs = labels.resolve_segments(d, transcript.read_best(d))
    assert [s.speaker for s in segs] == ["Bob", "Dana", "Dana", "Bob"]
    assert [s.speaker_id for s in segs] == ["P:1a2b3c4d", "G:dana", "G:dana", "P:1a2b3c4d"]
    # lines that already showed the enrolled person are not "moved"; a guest's lines always are
    moved = labels.reassigned_lines(d, transcript.read_best(d))
    assert [(s.seq, s.speaker) for s, _, _ in moved] == [(2, "Dana"), (3, "Dana"), (4, "Bob")]
    labels.add_rules(d, [{"source": "loopback", "t_start": 6.5, "t_end": 8.0, "ns": "live",
                          "to": {"name": "Erin"}}])
    assert labels.resolve_segments(d, transcript.read_best(d))[2].speaker == "Erin"
    assert set(labels.reassign_targets(d)) == {"G:dana", "P:1a2b3c4d", "G:erin"}


def test_final_lines_follow_the_pins_without_any_correction(tmp_path):
    d = call_session()
    lines = transcript.read_best(d)
    assert labels.resolve_final(d, lines) == lines  # nothing to apply
    participants.update(d, sources={"loopback": {"name": "Dana"}})
    assert [s.speaker for s in labels.resolve_final(d, lines)] == [
        "Bob", "Dana", "Dana", "Speaker 2"]


def test_tracker_skips_recognition_for_a_pinned_stream(tmp_path):
    participants.update(tmp_path, sources={"loopback": {"name": "Dana"}})
    tracker = SpeakerTracker(FakeEmbedder(), turn_cfg(), None, SessionLabels(tmp_path),
                             participants_dir=tmp_path)
    turns = tracker.identify_turns("loopback", tones((220.0, 4.0), (330.0, 2.0), (220.0, 4.0)))
    assert [(t.t_start, t.t_end, t.label.speaker_id, t.label.name) for t in turns] == [
        (0.0, 10.0, "G:dana", "Dana")]
    assert not turns[0].label.provisional and turns[0].label.embedding is not None
    assert tracker.clusterer.cluster_ids == []  # nothing was clustered
    mic = tracker.identify_turns("mic", tones((220.0, 4.0)))  # the other stream as usual
    assert mic[0].label.speaker_id == "S1"


def test_tracker_pools_the_voice_of_an_enrolled_person_on_a_pinned_stream(tmp_path):
    participants.update(tmp_path, sources={"mic": {"name": "Bob", "profile_id": "1a2b3c4d"}})
    tracker = SpeakerTracker(FakeEmbedder(), turn_cfg(), None, SessionLabels(tmp_path),
                             participants_dir=tmp_path)
    label = tracker.identify_turns("mic", tones((220.0, 4.0)))[0].label
    assert (label.speaker_id, label.name) == ("P:1a2b3c4d", "Bob")
    pool = tracker._pools["P:1a2b3c4d"]
    assert pool.embs and abs(pool.seconds - 4.0) < 1e-6
    assert SessionLabels(tmp_path).load()["profiles"]["1a2b3c4d"] == "Bob"


def test_participants_api_sets_and_clears_a_source(make_ui):
    d = call_session()
    sid = d.name
    _, c = make_ui()
    dana = fake_person("Dana", 2)
    code, res = c.post(f"/api/sessions/{sid}/participants",
                       {"sources": {"loopback": {"profile": dana.id}}})
    assert code == 200
    assert res["participants"]["sources"] == {"loopback": {"name": "Dana", "profile_id": dana.id}}
    segs = c.get(f"/api/sessions/{sid}")[1]["segments"]
    assert [s["speaker"] for s in segs if s["source"] == "loopback"] == ["Dana", "Dana"]
    assert c.post(f"/api/sessions/{sid}/participants",
                  {"sources": {"usb": {"name": "Erin"}}})[0] == 400
    assert c.post(f"/api/sessions/{sid}/participants", {"sources": {"mic": "Erin"}})[0] == 400
    code, res = c.post(f"/api/sessions/{sid}/participants", {"sources": {"loopback": None}})
    assert code == 200 and "sources" not in res["participants"]


def test_record_start_writes_the_sources_and_adds_the_people(make_ui):
    from .test_ui import burst_audio, fake_engine_factory, wait_for

    _, c = make_ui(engine_factory=fake_engine_factory(burst_audio()))
    dana = fake_person("Dana", 2)
    for bad in ({"usb": {"name": "Erin"}}, {"mic": "Erin"}, ["mic"]):
        assert c.post("/api/record/start", {"mic": True, "loopback": False,
                                            "sources": bad})[0] == 400
    status, _ = c.post("/api/record/start", {
        "mic": True, "loopback": False,
        "sources": {"mic": {"name": "Erin"}, "loopback": {"profile": dana.id}}})
    assert status == 200
    sid = wait_for(lambda: c.get("/api/status")[1]["recorder"]["session"])
    part = c.get(f"/api/sessions/{sid}/participants")[1]["participants"]
    assert part["sources"] == {"mic": {"name": "Erin"},
                               "loopback": {"name": "Dana", "profile_id": dana.id}}
    assert part["profiles"] == [dana.id] and part["guests"] == ["Erin"]
    c.post("/api/record/stop")
    wait_for(lambda: c.get("/api/status")[1]["recorder"]["state"] == "idle")
