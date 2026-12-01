"""Guests: people in a meeting without a voice profile (fake names and random vectors only)."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from steno import ops, participants, profile_updates
from steno.config import Config, ProfilesConfig
from steno.labels import SessionLabels
from steno.profiles import ProfileStore, SessionEmbeddings, SessionWindows
from steno.speakers import SpeakerTracker

from .synth import FakeEmbedder
from .test_speakers import three_people, tones, turn_cfg
from .test_ui import make_session, make_ui, wait_for

__all__ = ["make_ui"]  # fixture re-export


# --------------------------------------------------------------------------- live tracker


def guest_tracker(tmp_path, store=None, **cfg_kw):
    return SpeakerTracker(FakeEmbedder(), turn_cfg(**cfg_kw), store, SessionLabels(tmp_path),
                          participants_dir=tmp_path)


def talk(t, freq, rounds=2, seconds=5.0):
    """Segments of one fake voice: two of 5 s confirm a cluster (3.5 s from 2 segments)."""
    return [t.identify_turns("mic", tones((freq, seconds))) for _ in range(rounds)][-1]


def test_a_guest_list_without_profiles_matches_nobody_live(tmp_path):
    store = ProfileStore()
    three_people(store)
    participants.write(tmp_path, participants.Participants((), None, ("Dana",)))
    t = guest_tracker(tmp_path, store)
    turn = t.identify_turns("mic", tones((220.0, 4.0)))[0]  # Alice's voice, but Alice is not here
    assert not turn.label.speaker_id.startswith("P:") and turn.label.name != "Alice"


def test_the_only_guest_is_named_after_the_only_new_voice(tmp_path):
    store = ProfileStore()
    people = three_people(store)
    participants.write(tmp_path, participants.Participants((people["Alice"].id,), None, ("Dana",)))
    t = guest_tracker(tmp_path, store)
    assert talk(t, 220.0)[0].label.name == "Alice"  # an enrolled person: matched as usual
    assert t.identify_turns("mic", tones((330.0, 5.0)))[0].label.name == "Speaker 1"  # no proof yet
    turn = talk(t, 330.0, rounds=1)[0]
    assert turn.label.speaker_id == "S1" and turn.label.name == "Dana"
    assert SessionLabels(tmp_path).load()["clusters"]["S1"] == {"name": "Dana"}  # label layer only
    assert len(ProfileStore().list()) == 3  # no profile was created


def test_a_guest_is_not_assigned_when_it_is_ambiguous(tmp_path):
    def run(guests, count=None, setup=None, voices=(330.0, 330.0)):
        d = tmp_path / f"s{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        participants.write(d, participants.Participants((), count, guests))
        t = guest_tracker(d)
        if setup:
            setup(SessionLabels(d))
        for freq in voices:  # one 5 s segment per entry
            talk(t, freq, rounds=1)
        return SessionLabels(d).load()["clusters"]

    assert run(("Dana",))["S1"]["name"] == "Dana"  # the baseline: one guest, one voice
    # a second voice appears before the first one is confirmed: which of the two is Dana?
    two_voices = run(("Dana",), voices=(330.0, 440.0, 330.0, 440.0))
    assert not any(c.get("name") for c in two_voices.values())
    two_guests = run(("Dana", "Eve"))
    assert not any(c.get("name") for c in two_guests.values())
    unlisted = run(("Dana",), count=3)  # somebody who is not listed is expected as well
    assert not any(c.get("name") for c in unlisted.values())
    assert run(("Dana",), count=1)["S1"]["name"] == "Dana"  # count equal to the list: fine
    by_hand = run(("Dana",), setup=lambda lab: lab.set_cluster_name("S1", "Bertil", None))
    assert by_hand["S1"]["name"] == "Bertil"  # a name given by hand stays


def test_a_cluster_with_too_little_speech_is_not_given_to_the_guest(tmp_path):
    participants.write(tmp_path, participants.Participants((), None, ("Dana",)))
    t = guest_tracker(tmp_path, confirm_s=1.0)
    talk(t, 330.0, rounds=2, seconds=1.5)  # confirmed (1 s), but under cluster_match_s (4 s)
    assert not any(c.get("name") for c in SessionLabels(tmp_path).load()["clusters"].values())
    talk(t, 330.0, rounds=1, seconds=4.0)
    assert SessionLabels(tmp_path).load()["clusters"]["S1"]["name"] == "Dana"


# --------------------------------------------------------------------------- a session with voices

# S1 speaks 0-20 s, S2 25-50 s (both in one stream); voice vectors are random and fake
LINES = [
    (0.0, 20.0, "Speaker 1", "S1", "the first voice talks for a while"),
    (25.0, 50.0, "Speaker 2", "S2", "the second voice talks longer"),
]


def voices_session(started="2026-01-01T10:00:00", lines=LINES, seed=3):
    rng = np.random.default_rng(seed)
    writer = make_session(started, lines)
    voice = [rng.normal(size=192) for _ in range(2)]
    win = SessionWindows(writer.dir)
    for t in np.arange(0.0, 50.0, 0.75):
        who = 0 if t < 22.0 else 1
        if 20.0 < t < 25.0:
            continue
        v = voice[who] + rng.normal(scale=0.05, size=192)
        win.add("mic", float(t), float(t) + 1.5, (v / np.linalg.norm(v)).astype(np.float32))
    win.close()
    return writer.dir, [v / np.linalg.norm(v) for v in voice]


def name_cluster_label(session, cluster, name):
    SessionLabels(session).set_cluster_name(cluster, name, None)


def test_a_named_guest_keeps_a_pending_voice_that_is_encrypted(tmp_path):
    session, (_, voice_b) = voices_session()
    name_cluster_label(session, "S2", "Dana")
    assert ops.sync_guest_voices(session, ["Dana", "Eve"], 15.0) == ["Dana"]  # Eve has no cluster
    assert (session / profile_updates.DATA_NAME).read_bytes().startswith(
        (b"STENO-DPAPI1", b"STENO-PLAIN1"))
    (row,) = profile_updates.summary(session)
    assert row["guest"] is True and row["reason"] == "" and row["name"] == "Dana"
    assert row["id"] == profile_updates.guest_id("dana") and row["seconds"] == 25.0
    assert 3 <= row["samples"] <= 30
    plain = (session / profile_updates.SUMMARY_NAME).read_text(encoding="utf-8")
    assert "embedding" not in plain
    (item,) = profile_updates.load(session)
    assert item.guest and float(item.embeddings.mean(axis=0) @ voice_b) > 0.9  # the second voice


def test_applying_a_guest_creates_a_profile_from_its_own_voice(tmp_path):
    session, (_, voice_b) = voices_session()
    name_cluster_label(session, "S2", "Dana")
    ops.sync_guest_voices(session, ["Dana"], 15.0)
    store = ProfileStore()
    created = {}
    gid = profile_updates.guest_id("Dana")
    added = profile_updates.resolve(session, store, apply=[gid], created=created)
    assert list(added) == [gid] and added[gid] >= 3
    profile = store.find_by_name("Dana")
    assert profile is not None and created[gid].id == profile.id
    assert float(profile.centroid() @ voice_b) > 0.9
    assert profile.tags[0] == session.name
    assert profile_updates.summary(session) == []
    assert not (session / profile_updates.DATA_NAME).exists()


def test_a_guest_with_too_little_speech_is_listed_but_cannot_be_applied(tmp_path):
    session, _ = voices_session()
    name_cluster_label(session, "S1", "Dana")  # 20 s of speech, 25 s are asked for below
    ops.sync_guest_voices(session, ["Dana"], 25.0)
    (row,) = profile_updates.summary(session)
    assert "20 s" in row["reason"] and "25 s" in row["reason"]
    store = ProfileStore()
    assert profile_updates.resolve(session, store, apply=[row["id"]]) == {}
    assert store.list() == [] and len(profile_updates.summary(session)) == 1  # stays pending
    profile_updates.resolve(session, store, skip=[row["id"]])
    assert profile_updates.summary(session) == []


def test_a_guest_whose_name_exists_by_now_extends_that_person(tmp_path):
    session, _ = voices_session()
    name_cluster_label(session, "S2", "Dana")
    ops.sync_guest_voices(session, ["Dana"], 15.0)
    store = ProfileStore()
    dana = store.create("dana", np.random.default_rng(1).normal(size=(3, 192)).astype(np.float32))
    (row,) = profile_updates.prune(session, store)
    assert row["existing"] == "dana"  # the notice offers "Add to existing dana"
    created = {}
    gid = row["id"]
    profile_updates.resolve(session, store, apply=[gid], created=created)
    assert len(store.list()) == 1 and created[gid].id == dana.id
    assert len(store.get(dana.id).embeddings) > 3


def test_people_updates_and_guest_updates_live_side_by_side(tmp_path):
    session, _ = voices_session()
    store = ProfileStore()
    alice = store.create("Alice", np.random.default_rng(2).normal(size=(3, 192)))
    name_cluster_label(session, "S2", "Dana")
    ops.sync_guest_voices(session, ["Dana"], 15.0)
    new = np.random.default_rng(5).normal(size=(2, 192))
    profile_updates.write_people(session, [profile_updates.Pending(alice.id, "Alice", 60.0, new)])
    assert {r["name"] for r in profile_updates.summary(session)} == {"Alice", "Dana"}
    profile_updates.write_people(session, [])  # replaces the people only
    assert [r["name"] for r in profile_updates.summary(session)] == ["Dana"]


def test_the_tracker_keeps_the_guests_voice_when_the_meeting_ends(tmp_path):
    session, _ = voices_session()
    name_cluster_label(session, "S2", "Dana")
    participants.write(session, participants.Participants((), None, ("Dana",)))
    t = SpeakerTracker(FakeEmbedder(), turn_cfg(), ProfileStore(), SessionLabels(session),
                       participants_dir=session, profiles_cfg=ProfilesConfig())
    t.close()
    assert [r["name"] for r in profile_updates.summary(session)] == ["Dana"]
    off = voices_session("2026-01-02T10:00:00", seed=4)[0]
    name_cluster_label(off, "S2", "Dana")
    participants.write(off, participants.Participants((), None, ("Dana",)))
    SpeakerTracker(FakeEmbedder(), turn_cfg(), ProfileStore(), SessionLabels(off),
                   participants_dir=off, profiles_cfg=ProfilesConfig(update="off")).close()
    assert profile_updates.summary(off) == []  # "never learn" also covers guests


def test_the_final_speakers_windows_give_the_guests_voice(tmp_path):
    session, (voice_a, _) = voices_session()
    rows = [(0.0, 21.0, "S1", "Speaker 1"), (24.0, 50.0, "S2", "Speaker 2")]
    (session / "final.jsonl").write_text("\n".join(json.dumps({
        "v": 1, "seq": i + 1, "t_start": a, "t_end": b, "wall": "x", "source": "mic",
        "speaker": name, "text": "t", "lang": "sv", "speaker_id": sid, "final": True})
        for i, (a, b, sid, name) in enumerate(rows)) + "\n", encoding="utf-8")
    item = ops.guest_voice_of_final(session, "S1", "Dana", 15.0)
    assert item is not None and item.guest and item.reason == ""
    assert float(item.embeddings.mean(axis=0) @ voice_a) > 0.9
    assert ops.guest_voice_of_final(session, "S9", "Nobody") is None


# --------------------------------------------------------------------------- the API


def post(c, session, body):
    return c.post(f"/api/sessions/{session.name}/participants", body)


def test_guests_through_the_participants_api(make_ui):
    session, _ = voices_session()
    _, c = make_ui()
    ProfileStore().create("Alice", np.random.default_rng(1).normal(size=(3, 192)))
    status, res = post(c, session, {"add_guest": "  Dana  Ek "})
    assert status == 200 and res["participants"]["guests"] == ["Dana Ek"]
    assert c.get(f"/api/sessions/{session.name}")[1]["participants"]["guests"] == ["Dana Ek"]
    assert post(c, session, {"add_guest": "dana ek"})[1]["participants"]["guests"] == ["Dana Ek"]
    assert post(c, session, {"add_guest": "Eve", "count": 3})[1]["participants"]["count"] == 3
    res = post(c, session, {"remove_guest": "DANA EK"})[1]
    assert res["participants"]["guests"] == ["Eve"]
    assert post(c, session, {"guests": ["Fay", "Gus"]})[1]["participants"]["guests"] == [
        "Fay", "Gus"]
    data = json.loads((session / "participants.json").read_text(encoding="utf-8"))
    assert data["guests"] == ["Fay", "Gus"] and "embedding" not in json.dumps(data)
    for bad in ({"add_guest": ""}, {"add_guest": "<script>"}, {"add_guest": "x" * 61},
                {"add_guest": 5}, {"guests": "Dana"}, {"guests": ["ok", "<b>"]},
                {"add_guest": "alice"},  # a person in People: add them from the list instead
                {"remove_guest": 7}):
        assert post(c, session, bad)[0] == 400, bad
    assert c.get(f"/api/sessions/{session.name}/participants")[1]["participants"]["guests"] == [
        "Fay", "Gus"]  # refused calls changed nothing


def test_record_start_takes_guests(make_ui):
    from steno import paths

    from .test_ui import burst_audio, fake_engine_factory

    _, c = make_ui(engine_factory=fake_engine_factory(burst_audio()))
    assert c.post("/api/record/start", {"mic": True, "loopback": False, "guests": "Dana"})[0] == 400
    assert c.post("/api/record/start", {"mic": True, "loopback": False, "guests": ["Dana", "<"]}
                  )[0] == 400
    status, _ = c.post("/api/record/start", {"mic": True, "loopback": False,
                                             "guests": ["Dana", "dana", "Eve"], "speakers": 3})
    assert status == 200
    sid = wait_for(lambda: c.get("/api/status")[1]["recorder"]["session"])
    cur = c.get(f"/api/sessions/{sid}/participants")[1]["participants"]
    assert cur == {"profiles": [], "guests": ["Dana", "Eve"], "count": 3}
    assert (paths.sessions_dir() / sid / "participants.json").exists()
    c.post("/api/record/stop")
    wait_for(lambda: c.get("/api/status")[1]["recorder"]["state"] == "idle")


def test_naming_a_speaker_after_a_guest_offers_to_save_the_voice(make_ui):
    session, (_, voice_b) = voices_session()
    _, c = make_ui()
    sid = session.name
    post(c, session, {"add_guest": "Dana"})
    assert c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"] == []
    status, _ = c.post(f"/api/sessions/{sid}/name", {"speaker": "S2", "name": "Dana"})
    assert status == 200  # label only: nothing is stored yet ...
    assert ProfileStore().list() == []
    (row,) = c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"]  # ... but it is offered
    assert row["guest"] and row["name"] == "Dana" and row["reason"] == ""
    assert row["existing"] is None
    assert c.get(f"/api/sessions/{sid}")[1]["profile_updates"][0]["id"] == row["id"]
    assert "embedding" not in json.dumps(row)

    status, res = c.post(f"/api/sessions/{sid}/profile-updates", {"apply": [row["id"]]})
    assert status == 200 and res["applied"] == {row["id"]: row["samples"]} and res["updates"] == []
    (dana,) = ProfileStore().list()
    assert dana.name == "Dana" and float(dana.centroid() @ voice_b) > 0.9
    cur = c.get(f"/api/sessions/{sid}/participants")[1]["participants"]
    assert cur["guests"] == [] and cur["profiles"] == [dana.id]  # the guest is a person now
    entry = SessionLabels(session).load()["clusters"]["S2"]
    assert entry == {"name": "Dana", "profile_id": dana.id}  # the speaker is tied to the profile
    assert not (session / profile_updates.DATA_NAME).exists()


def test_skipping_a_guests_voice_discards_it_and_the_name_stays(make_ui):
    session, _ = voices_session()
    _, c = make_ui()
    sid = session.name
    post(c, session, {"add_guest": "Dana"})
    c.post(f"/api/sessions/{sid}/name", {"speaker": "S2", "name": "Dana"})
    (row,) = c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"]
    status, res = c.post(f"/api/sessions/{sid}/profile-updates", {"skip": [row["id"]]})
    assert status == 200 and res == {"applied": {}, "updates": []}
    assert ProfileStore().list() == []
    assert SessionLabels(session).load()["clusters"]["S2"]["name"] == "Dana"
    assert not (session / profile_updates.DATA_NAME).exists()


def test_a_guest_without_enough_speech_cannot_be_applied_through_the_api(make_ui):
    session, _ = voices_session(lines=[
        (0.0, 20.0, "Speaker 1", "S1", "first voice"), (25.0, 30.0, "Speaker 2", "S2", "short")])
    _, c = make_ui()
    sid = session.name
    post(c, session, {"add_guest": "Dana"})
    c.post(f"/api/sessions/{sid}/name", {"speaker": "S2", "name": "Dana"})
    (row,) = c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"]
    assert row["reason"]  # shown disabled in the notice
    status, res = c.post(f"/api/sessions/{sid}/profile-updates", {"apply": [row["id"]]})
    assert status == 400 and "speech" in res["error"]
    assert ProfileStore().list() == []
    assert c.post(f"/api/sessions/{sid}/profile-updates", {"skip": "all"})[0] == 200


def test_no_voice_is_offered_when_learning_is_off_or_the_name_is_not_a_guest(make_ui):
    session, _ = voices_session()
    _, c = make_ui(cfg=replace(Config(), profiles=ProfilesConfig(update="off")))
    sid = session.name
    post(c, session, {"add_guest": "Dana"})
    c.post(f"/api/sessions/{sid}/name", {"speaker": "S2", "name": "Dana"})
    assert c.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"] == []
    _, c2 = make_ui()
    c2.post(f"/api/sessions/{sid}/name", {"speaker": "S1", "name": "Visitor"})  # not a guest
    assert c2.get(f"/api/sessions/{sid}/profile-updates")[1]["updates"] == []


def test_remembering_the_voice_when_naming_turns_the_guest_into_a_person(make_ui):
    session, (_, voice_b) = voices_session()
    emb = SessionEmbeddings(session)
    emb.add(2, voice_b)  # the line of S2 (>= 2 s) carries an embedding to learn from
    emb.close()
    _, c = make_ui()
    sid = session.name
    post(c, session, {"add_guest": "Dana"})
    status, res = c.post(f"/api/sessions/{sid}/name", {
        "speaker": "S2", "name": "Dana", "save_profile": True})
    assert status == 200 and "created" in res["message"]
    (dana,) = ProfileStore().list()
    cur = c.get(f"/api/sessions/{sid}/participants")[1]["participants"]
    assert cur["guests"] == [] and cur["profiles"] == [dana.id]


def test_starting_a_list_keeps_the_people_already_recognised_in_it(make_ui):
    store = ProfileStore()
    rng = np.random.default_rng(8)
    alice = store.create("Alice", rng.normal(size=(3, 192)))
    bob = store.create("Bob", rng.normal(size=(3, 192)))
    writer = make_session("2026-01-01T10:00:00", [
        (0.0, 3.0, "Alice", f"P:{alice.id}", "hello"), (3.5, 7.0, "Speaker 1", "S1", "hi")])
    _, c = make_ui()
    # "everybody" becomes a list: Alice was recognised, so she must stay matched
    res = post(c, writer.dir, {"add_guest": "Dana"})[1]
    assert res["participants"]["profiles"] == [alice.id] and res["participants"]["guests"] == [
        "Dana"]
    participants.write(writer.dir, participants.Participants())
    res = post(c, writer.dir, {"add": bob.id})[1]
    assert res["participants"]["profiles"] == [alice.id, bob.id]
    # a list that exists is only added to
    assert post(c, writer.dir, {"remove": alice.id})[1]["participants"]["profiles"] == [bob.id]
    assert post(c, writer.dir, {"add_guest": "Eve"})[1]["participants"]["profiles"] == [bob.id]


def test_guest_names_are_text_only_and_stored_without_voices(tmp_path):
    with pytest.raises(ValueError):
        profile_updates.put_guest(tmp_path, profile_updates.Pending(
            "g1", "Dana", 1.0, np.zeros((0, 4), dtype=np.float32), guest=True))
