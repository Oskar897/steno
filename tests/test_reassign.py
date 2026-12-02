"""Reassign speakers ("Who is this?"): corrections on top of the labels, for any speaker, during and
after a meeting (fake names, random vectors and synthetic tones only)."""

from __future__ import annotations

import json

import numpy as np

from steno import finalize as fz
from steno import labels, ops, participants, profile_updates, transcript
from steno.labels import SessionLabels
from steno.profiles import ProfileStore, SessionWindows
from steno.speakers import SpeakerTracker

from .synth import FakeEmbedder
from .test_guests import talk
from .test_speakers import three_people, turn_cfg
from .test_ui import fake_person, make_session, make_ui

__all__ = ["make_ui"]  # fixture re-export


def person_lines(pid, other="S2"):
    """A meeting where the first voice was recognised as an enrolled person (``P:<pid>``)."""
    return [
        (0.0, 20.0, "Bob", f"P:{pid}", "the first voice talks for a while"),
        (25.0, 40.0, "Speaker 2", other, "the second voice answers"),
        (45.0, 70.0, "Bob", f"P:{pid}", "the first voice goes on"),
    ]


def with_windows(session, seed=3):
    """Fake window embeddings: voice 0 for 0-22 s and 45-70 s, voice 1 for 22-45 s."""
    rng = np.random.default_rng(seed)
    voice = [rng.normal(size=192) for _ in range(2)]
    win = SessionWindows(session)
    for t in np.arange(0.0, 70.0, 0.75):
        who = 1 if 22.0 <= t < 45.0 else 0
        v = voice[who] + rng.normal(scale=0.05, size=192)
        win.add("mic", float(t), float(t) + 1.5, (v / np.linalg.norm(v)).astype(np.float32))
    win.close()
    return [v / np.linalg.norm(v) for v in voice]


def shown(client, sid):
    d = client.get(f"/api/sessions/{sid}")[1]
    return [(s["seq"], s["speaker"], s["speaker_id"]) for s in d["segments"]], d


# --------------------------------------------------------------------------- the label layer


def test_a_speaker_rule_moves_the_lines_from_a_time_on_and_later_rules_win(tmp_path):
    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    d = writer.dir
    labels.add_rules(d, [{"speaker": "P:1a2b3c4d", "from": 40.0, "to": {"name": "Dana"}}])
    segs = labels.resolve_segments(d, transcript.read_best(d))
    assert [s.speaker for s in segs] == ["Bob", "Speaker 2", "Dana"]
    assert segs[2].speaker_id == "G:dana"
    labels.add_rules(d, [{"speaker": "P:1a2b3c4d", "from": 0.0, "to": {"name": "Eve"}}])
    assert [s.speaker for s in labels.resolve_segments(d, transcript.read_best(d))] == [
        "Eve", "Speaker 2", "Dana"]  # the Bob lines are Eve now; the already moved one is Dana
    # a rule sees what the earlier ones made: all of Dana's lines go to Fred
    labels.add_rules(d, [{"speaker": "G:dana", "from": 0.0, "to": {"name": "Fred"}}])
    assert [s.speaker for s in labels.resolve_segments(d, transcript.read_best(d))] == [
        "Eve", "Speaker 2", "Fred"]


def test_a_line_rule_replaces_the_same_line_and_matches_by_time_not_number(tmp_path):
    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    d = writer.dir
    line = {"source": "mic", "t_start": 25.0, "t_end": 40.0, "ns": "live"}
    labels.add_rules(d, [{**line, "to": {"name": "Dana"}}])
    labels.add_rules(d, [{**line, "to": {"name": "Eve"}}])
    assert len(labels.read_rules(d)) == 1
    assert [s.speaker for s in labels.resolve_segments(d, transcript.read_best(d))][1] == "Eve"
    # a final line (renumbered, cut differently) is moved when the rule covers half of it
    final = [
        transcript.Segment(1, 24.0, 40.0, "x", "mic", "Speaker 1", "t", "sv", speaker_id="S1",
                           final=True),
        transcript.Segment(2, 40.0, 60.0, "x", "mic", "Speaker 1", "t", "sv", speaker_id="S1",
                           final=True)]
    assert [s.speaker for s in labels.resolve_final(d, final)] == ["Eve", "Speaker 1"]


def test_a_final_line_rule_only_meets_the_same_final_speaker(tmp_path):
    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    d = writer.dir
    labels.add_rules(d, [{"source": "mic", "t_start": 10.0, "t_end": 14.0, "ns": "final",
                          "was": "S1", "to": {"name": "Dana"}}])
    overlapping = [
        transcript.Segment(1, 10.0, 14.0, "x", "mic", "A", "t", "sv", speaker_id="S1", final=True),
        transcript.Segment(2, 10.5, 14.0, "x", "mic", "B", "t", "sv", speaker_id="S2", final=True)]
    assert [s.speaker for s in labels.resolve_final(d, overlapping)] == ["Dana", "B"]


def test_reassign_json_is_plain_and_a_damaged_file_is_nothing(tmp_path):
    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    d = writer.dir
    labels.add_rules(d, [{"speaker": "S2", "from": 0.0,
                          "to": {"name": "Alice", "profile_id": "5e6f7a8b"}}])
    data = json.loads((d / labels.REASSIGN_NAME).read_text(encoding="utf-8"))
    assert data["v"] == 1 and data["rules"][0]["to"] == {"name": "Alice", "profile_id": "5e6f7a8b"}
    assert SessionLabels(d).load()["profiles"]["5e6f7a8b"] == "Alice"
    (d / labels.REASSIGN_NAME).write_text("{not json", encoding="utf-8")
    assert labels.read_rules(d) == []
    assert [s.speaker for s in labels.resolve_segments(d, transcript.read_best(d))][1] == (
        "Speaker 2")


# --------------------------------------------------------------------------- the API


def test_reassigning_a_recognised_person_for_all_lines(make_ui):
    bob = fake_person("Bob", 0)
    writer = make_session("2026-01-01T10:00:00", person_lines(bob.id))
    _, c = make_ui()
    sid = writer.dir.name
    before = len(ProfileStore().get(bob.id).embeddings)
    status, res = c.post(f"/api/sessions/{sid}/reassign",
                         {"speaker": f"P:{bob.id}", "scope": "all", "name": "Teacher Dana"})
    assert status == 200 and res["lines"] == 2 and res["excluded"] == [bob.id]
    lines, d = shown(c, sid)
    assert [x[1] for x in lines] == ["Teacher Dana", "Speaker 2", "Teacher Dana"]
    assert {s["name"] for s in d["speakers"]} == {"Teacher Dana", "Speaker 2"}
    assert all(s["can_reassign"] for s in d["speakers"])
    assert d["participants"]["excluded"] == [bob.id]  # not matched in this meeting any more
    md = (writer.dir / "transcript.md").read_text(encoding="utf-8")
    assert "Teacher Dana:" in md and "Bob" not in md
    assert len(ProfileStore().get(bob.id).embeddings) == before  # no profile was touched
    assert [p["name"] for p in c.get("/api/people")[1]["people"]] == ["Bob"]  # no new profile
    # the same again changes nothing and says so
    assert c.post(f"/api/sessions/{sid}/reassign",
                  {"speaker": "G:teacher dana", "scope": "all", "name": "Teacher Dana"})[0] == 400
    # putting him back in the meeting matches him again
    c.post(f"/api/sessions/{sid}/participants", {"add": bob.id})
    assert participants.read(writer.dir).excluded == ()


def test_reassigning_a_line_from_a_line_on_and_for_the_whole_speaker(make_ui):
    bob, alice = fake_person("Bob", 0), fake_person("Alice", 1)
    writer = make_session("2026-01-01T10:00:00", person_lines(bob.id))
    _, c = make_ui()
    sid, url = writer.dir.name, f"/api/sessions/{writer.dir.name}/reassign"
    # this line only: Bob stays recognised and stays a candidate
    status, res = c.post(url, {"seq": 3, "scope": "line", "profile": alice.id})
    assert status == 200 and res["excluded"] == [] and res["profile"] == alice.id
    assert [x[1] for x in shown(c, sid)[0]] == ["Bob", "Speaker 2", "Alice"]
    assert shown(c, sid)[0][2][2] == f"P:{alice.id}"
    assert participants.read(writer.dir).excluded == ()
    # a typed name of somebody in People is that person
    status, res = c.post(url, {"seq": 1, "scope": "line", "name": " alice "})
    assert status == 200 and res["name"] == "Alice" and res["profile"] == alice.id
    # from this line on: speaker 2's lines from line 2 on (here just one)
    status, res = c.post(url, {"seq": 2, "scope": "from", "name": "Bertil"})
    assert status == 200
    assert [x[1] for x in shown(c, sid)[0]] == ["Alice", "Bertil", "Alice"]
    # the clicked line decides where "from" starts
    c2 = make_session("2026-01-01T11:00:00", [
        (0.0, 5.0, "Speaker 1", "S1", "one"), (6.0, 9.0, "Speaker 1", "S1", "two"),
        (10.0, 14.0, "Speaker 1", "S1", "three")])
    url2 = f"/api/sessions/{c2.dir.name}/reassign"
    assert c.post(url2, {"seq": 2, "scope": "from", "name": "Cecilia"})[0] == 200
    assert [x[1] for x in shown(c, c2.dir.name)[0]] == ["Speaker 1", "Cecilia", "Cecilia"]
    # "all lines of Speaker 1" are the lines that still show Speaker 1: the fixed ones stay fixed
    assert c.post(url2, {"seq": 1, "scope": "all", "name": "Dagny"})[0] == 200
    assert [x[1] for x in shown(c, c2.dir.name)[0]] == ["Dagny", "Cecilia", "Cecilia"]
    assert c.post(url2, {"speaker": "G:cecilia", "scope": "all", "name": "Dagny"})[0] == 200
    assert {x[1] for x in shown(c, c2.dir.name)[0]} == {"Dagny"}


def test_reassign_validation_and_errors(make_ui):
    bob = fake_person("Bob", 0)
    writer = make_session("2026-01-01T10:00:00", person_lines(bob.id))
    _, c = make_ui()
    sid = writer.dir.name
    url = f"/api/sessions/{sid}/reassign"
    for bad in ({}, {"seq": 1}, {"seq": 1, "name": "A", "scope": "some"},
                {"seq": 1, "speaker": "S2", "name": "A"}, {"seq": "1", "name": "A"},
                {"seq": True, "name": "A"}, {"speaker": "S2", "scope": "line", "name": "A"},
                {"seq": 1, "scope": "line", "name": "  "}, {"seq": 1, "name": "x" * 200},
                {"seq": 1, "scope": "line", "name": "<b>"},
                {"seq": 1, "scope": "line", "profile": "ffffffff"},
                {"seq": 1, "scope": "line", "profile": "nope"},
                {"seq": 1, "name": "A", "view": "both"}):
        assert c.post(url, bad)[0] == 400, bad
    assert c.post(url, {"seq": 99, "scope": "line", "name": "A"})[0] == 404
    assert c.post(url, {"speaker": "S9", "name": "A"})[0] == 404
    assert c.post(url, {"seq": 1, "scope": "line", "name": "A", "view": "final"})[0] == 404
    assert c.post("/api/sessions/20200101-000000/reassign", {"seq": 1, "name": "A"})[0] == 404
    assert c.post(url, {"seq": 1, "scope": "line", "name": "A"}, token=None)[0] == 401
    assert not (writer.dir / labels.REASSIGN_NAME).exists()  # refused calls changed nothing


def test_reassign_is_refused_while_the_transcript_is_being_finalized(make_ui):
    from .test_ui import GatedRunner

    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    gate = GatedRunner()
    server, c = make_ui(runners={"finalize": gate})
    sid = writer.dir.name
    assert c.post(f"/api/sessions/{sid}/jobs", {"kind": "finalize"})[0] == 200
    status, res = c.post(f"/api/sessions/{sid}/reassign", {"seq": 1, "scope": "line", "name": "A"})
    assert status == 409 and "finalized" in res["error"]
    gate.release.set()


def test_a_guest_joins_the_meeting_list_only_when_it_has_one(make_ui):
    alice = fake_person("Alice", 1)
    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    _, c = make_ui()
    url = f"/api/sessions/{writer.dir.name}/reassign"
    assert c.post(url, {"seq": 2, "scope": "line", "name": "Bertil"})[0] == 200
    assert not participants.exists(writer.dir)  # naming never starts a list (it would narrow)
    participants.update(writer.dir, add=alice.id)
    assert c.post(url, {"seq": 2, "scope": "line", "name": "Cecilia"})[0] == 200
    assert participants.read(writer.dir).guests == ("Cecilia",)
    assert c.post(url, {"seq": 2, "scope": "line", "profile": alice.id})[0] == 200
    assert participants.read(writer.dir).profiles == (alice.id,)


def test_the_final_transcript_can_be_corrected_and_summary_text_follows(make_ui):
    bob = fake_person("Bob", 0)
    writer = make_session("2026-01-01T10:00:00", person_lines(bob.id))
    final = [
        {"v": 1, "seq": n + 1, "t_start": t0, "t_end": t1, "wall": "x", "source": "mic",
         "speaker": name, "text": f"line {n + 1}", "lang": "sv", "speaker_id": sid,
         "final": True}
        for n, (t0, t1, name, sid) in enumerate([
            (0.0, 10.0, "Bob", f"P:{bob.id}"), (10.0, 20.0, "Bob", f"P:{bob.id}"),
            (25.0, 40.0, "Speaker 1", "S1"), (45.0, 70.0, "Bob", f"P:{bob.id}")])]
    (writer.dir / "final.jsonl").write_text(
        "\n".join(json.dumps(x) for x in final) + "\n", encoding="utf-8")
    (writer.dir / "summary.md").write_text("# Summary\nBob said things\n", encoding="utf-8")
    _, c = make_ui()
    sid, url = writer.dir.name, f"/api/sessions/{writer.dir.name}/reassign"
    status, res = c.post(url, {"seq": 2, "scope": "from", "name": "Dana"})  # final is the default
    assert status == 200 and res["lines"] == 2 and res["stale"] == ["summary"]
    assert "summary" in res["message"]
    lines, d = shown(c, sid)
    assert d["view"] == "final"
    assert [x[1] for x in lines] == ["Bob", "Dana", "Speaker 1", "Dana"]
    assert res["excluded"] == [bob.id]
    # the files other tools read, and what summary / to-do / clean-up send
    final_md = (writer.dir / "final.md").read_text(encoding="utf-8")
    assert "Dana:" in final_md and final_md.count("Bob:") == 1
    from steno import llm

    segments, kind = llm.load_transcript(writer.dir)
    assert kind == "final" and [s.speaker for s in segments] == [
        "Bob", "Dana", "Speaker 1", "Dana"]
    assert fz.read_final(writer.dir)[1].speaker == "Bob"  # final.jsonl itself is not rewritten
    # the live view of the same meeting follows by time
    live = c.get(f"/api/sessions/{sid}?view=live")[1]["segments"]
    assert [s["speaker"] for s in live] == ["Bob", "Speaker 2", "Dana"]
    # all lines of a final speaker, by its name
    status, res = c.post(url, {"speaker": "S1", "scope": "all", "name": "Eve", "view": "final"})
    assert status == 200 and shown(c, sid)[0][2][1] == "Eve"


def test_finalize_carries_the_corrected_names_as_names_set_by_hand(tmp_path):
    bob_id = "1a2b3c4d"
    writer = make_session("2026-01-01T10:00:00", person_lines(bob_id))
    d = writer.dir
    SessionLabels(d).set_profile_name(bob_id, "Bob")
    plain = fz.live_names(d, transcript.read_best(d))
    assert [(n.name, n.locked) for n in plain] == [("Bob", False), ("Bob", False)]
    labels.add_rules(d, [{"speaker": f"P:{bob_id}", "from": 0.0, "to": {"name": "Dana"}}])
    moved = fz.live_names(d, transcript.read_best(d))
    assert [(n.name, n.profile_id, n.locked) for n in moved] == [
        ("Dana", None, True), ("Dana", None, True)]


# --------------------------------------------------------------------------- voices


def test_a_new_name_offers_the_voice_of_exactly_the_moved_lines(make_ui):
    bob = fake_person("Bob", 0)
    writer = make_session("2026-01-01T10:00:00", person_lines(bob.id))
    voices = with_windows(writer.dir)
    # what the tracker keeps for Bob: window embeddings, three from line 1 and one from line 3
    win = SessionWindows.load(writer.dir)
    picks = [0, 5, 10, int(np.flatnonzero(win.t0 >= 50.0)[0])]
    profile_updates.write(writer.dir, [profile_updates.Pending(
        bob.id, "Bob", 60.0, win.emb[picks])])
    _, c = make_ui()
    sid, url = writer.dir.name, f"/api/sessions/{writer.dir.name}/reassign"
    status, res = c.post(url, {"seq": 1, "scope": "line", "name": "Dana"})
    assert status == 200
    # 20 s of line 1: 'Dana' (a new person) can be saved from just those windows
    assert res["offer"]["name"] == "Dana" and res["offer"]["guest"] is True
    assert res["offer"]["seconds"] == 20.0
    (item,) = [i for i in profile_updates.load(writer.dir) if i.guest]
    assert float(item.embeddings.mean(axis=0) @ voices[0]) > 0.9
    # the windows of the moved line are no longer pending samples of Bob
    (bob_item,) = [i for i in profile_updates.load(writer.dir) if not i.guest]
    assert bob_item.samples == 1  # only the window of line 3, which is still Bob
    updates = c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"]
    assert [(u["name"], u.get("guest")) for u in updates] == [("Bob", None), ("Dana", True)]
    # applying is the user's choice and creates the person; the corrected lines point at them
    status, res = c.post(f"/api/sessions/{sid}/profile-updates", {"apply": [updates[1]["id"]]})
    assert status == 200 and len(res["applied"]) == 1
    dana = ProfileStore().find_by_name("Dana")
    assert dana is not None
    assert labels.read_rules(writer.dir)[0]["to"]["profile_id"] == dana.id
    assert shown(c, sid)[0][0][1] == "Dana"


def test_an_existing_person_offers_adding_the_samples_never_automatically(make_ui):
    bob, alice = fake_person("Bob", 0), fake_person("Alice", 1)
    writer = make_session("2026-01-01T10:00:00", person_lines(bob.id))
    with_windows(writer.dir)
    _, c = make_ui()
    sid, url = writer.dir.name, f"/api/sessions/{writer.dir.name}/reassign"
    before = len(ProfileStore().get(alice.id).embeddings)
    status, res = c.post(url, {"speaker": f"P:{bob.id}", "scope": "all", "profile": alice.id})
    assert status == 200
    updates = c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"]
    assert len(updates) == 1 and updates[0]["name"] == "Alice" and updates[0]["existing"] == "Alice"
    assert len(ProfileStore().get(alice.id).embeddings) == before  # nothing learnt yet
    assert c.post(f"/api/sessions/{sid}/profile-updates", {"skip": "all"})[0] == 200
    assert len(ProfileStore().get(alice.id).embeddings) == before
    assert not (writer.dir / profile_updates.DATA_NAME).exists()


def test_too_little_speech_offers_no_voice(make_ui):
    writer = make_session("2026-01-01T10:00:00", [
        (0.0, 3.0, "Speaker 1", "S1", "short"), (4.0, 40.0, "Speaker 2", "S2", "long")])
    with_windows(writer.dir)
    _, c = make_ui()
    status, res = c.post(f"/api/sessions/{writer.dir.name}/reassign",
                         {"seq": 1, "scope": "line", "name": "Dana"})
    assert status == 200 and res["offer"] is None
    assert profile_updates.summary(writer.dir) == []


def test_no_offer_when_voice_updates_are_off(make_ui):
    import dataclasses

    from steno.config import Config

    cfg = dataclasses.replace(Config(), profiles=dataclasses.replace(
        Config().profiles, update="off"))
    writer = make_session("2026-01-01T10:00:00", person_lines("1a2b3c4d"))
    with_windows(writer.dir)
    _, c = make_ui(cfg=cfg)
    res = c.post(f"/api/sessions/{writer.dir.name}/reassign",
                 {"seq": 1, "scope": "line", "name": "Dana"})[1]
    assert res["offer"] is None and profile_updates.summary(writer.dir) == []


def test_corrected_voice_is_kept_when_a_recording_ends_and_wrong_samples_are_dropped(tmp_path):
    """The tracker's close step: the voice of corrected lines becomes a pending update and a person
    the meeting excluded gets no pending samples."""
    from steno.config import ProfilesConfig

    bob_id = "1a2b3c4d"
    writer = make_session("2026-01-01T10:00:00", person_lines(bob_id))
    d = writer.dir
    with_windows(d)
    labels.add_rules(d, [{"speaker": f"P:{bob_id}", "from": 0.0, "to": {"name": "Dana"}}])
    participants.update(d, exclude=bob_id)
    profile_updates.write(d, [profile_updates.Pending(
        bob_id, "Bob", 60.0, np.vstack([np.eye(192)[0]] * 3))])
    t = SpeakerTracker(FakeEmbedder(), turn_cfg(), None, SessionLabels(d),
                       profiles_cfg=ProfilesConfig(), participants_dir=d)
    t._offer_reassigned_voices()
    rows = profile_updates.summary(d)
    assert [r["name"] for r in rows] == ["Dana"] and rows[0]["guest"] is True
    assert ops.reassigned_voice(d, "G:dana")[1] == 45.0
    assert not [i for i in profile_updates.load(d) if not i.guest]


# --------------------------------------------------------------------------- live matching


def test_a_wrong_match_is_released_and_its_voice_becomes_the_chosen_speaker(tmp_path):
    store = ProfileStore()
    people = three_people(store)
    alice = people["Alice"]
    labels_ = SessionLabels(tmp_path)
    t = SpeakerTracker(FakeEmbedder(), turn_cfg(), store, labels_, participants_dir=tmp_path)
    assert talk(t, 220.0)[0].label.name == "Alice"  # the guest teacher is taken for Alice
    # the user says: all Alice's lines are Dana
    labels.add_rules(tmp_path, [{"speaker": f"P:{alice.id}", "from": 0.0,
                                 "to": {"name": "Dana"}}])
    participants.update(tmp_path, exclude=alice.id)
    t._maybe_reload(force=True)
    turn = t.identify_turns("mic", np.concatenate([_tone(220.0, 4.0)]))[0]
    assert turn.label.name == "Dana" and not turn.label.speaker_id.startswith("P:")
    assert SessionLabels(tmp_path).load()["clusters"][turn.label.speaker_id]["name"] == "Dana"
    # Alice is not matched any more, and nothing is learnt for her from this meeting
    assert all(p.id != alice.id for p in t._matcher.profiles)
    assert not any(k == f"P:{alice.id}" for k in t._pools)
    # somebody else's voice is still matched as usual
    assert talk(t, 330.0)[0].label.name == "Bob"


def _tone(freq, seconds):
    from .synth import tone

    return tone(seconds, 0.3, freq)


def test_excluding_a_person_in_the_participants_file():
    p = participants.Participants(("1a2b3c4d",), None, (), ("5e6f7a8b",))
    assert p.to_json()["excluded"] == ["5e6f7a8b"]
    assert "excluded" not in participants.Participants().to_json()  # unchanged for old files
    profiles = [type("P", (), {"id": i})() for i in ("1a2b3c4d", "5e6f7a8b", "9c0d1e2f")]
    assert [x.id for x in participants.restrict(profiles, p)] == ["1a2b3c4d"]
    everybody = participants.Participants((), None, (), ("5e6f7a8b",))
    assert [x.id for x in participants.restrict(profiles, everybody)] == ["1a2b3c4d", "9c0d1e2f"]
    assert not everybody.restricts
