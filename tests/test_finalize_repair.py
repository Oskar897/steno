"""finalize: post-assignment line repair (speaker changes a word or two off a sentence)."""

from __future__ import annotations

import json
from dataclasses import replace

from steno import finalize as fz
from steno import labels
from steno.config import Config
from steno.profiles import ProfileStore
from steno.windows import Word

from .test_finalize_refined import no_audio_deps, refined_session

A, B, C = "S1", "S2", "S3"


def seg(speaker, t0, *tokens, step=0.3, source="mic", lp=None):
    """A final line of fake words ``tokens`` spoken from ``t0``; ``(text, duration)`` pairs
    give a word its own length."""
    ws, t = [], t0
    for tok in tokens:
        text, dur = tok if isinstance(tok, tuple) else (tok, step)
        ws.append(Word(t, t + dur, text))
        t += dur
    return fz.FinalLine(source, ws[0].start, ws[-1].end, speaker, " ".join(w.text for w in ws),
                        "en", lp, tuple(ws))


def texts(lines):
    return [(fl.speaker_id, fl.text) for fl in lines]


def repair(lines, protected=(), **kw):
    return fz.repair_lines(lines, protected, **kw)


# --------------------------------------------------------------------------- text helpers


def test_punctuation_helpers():
    assert fz.ends_sentence("done.") and fz.ends_sentence('is it?"') and fz.ends_sentence("so…")
    assert not fz.ends_sentence("done,") and not fz.ends_sentence("done")
    assert fz.ends_open("done") and not fz.ends_open("done,") and not fz.ends_open("done.")
    assert fz.starts_lower("it?") and fz.starts_lower('"it') and not fz.starts_lower("It")
    assert fz.starts_upper("It") and not fz.starts_upper("1st") and not fz.starts_lower("1st")
    assert fz.is_backchannel([Word(0, 1, "Yeah,"), Word(1, 2, "mhm.")])
    assert not fz.is_backchannel([Word(0, 1, "Yeah"), Word(1, 2, "right")])
    assert not fz.is_backchannel([])


# --------------------------------------------------------------------------- sentence snap


def test_snap_moves_the_end_of_a_sentence_back_to_its_speaker():
    first = seg(A, 0.0, "alfa", "bravo", "charlie")
    # the change came a word early: "delta?" ends the first speaker's sentence
    lines = [first, seg(B, first.t_end, "delta?", "Echo", "foxtrot.")]
    out, rep = repair(lines)
    assert texts(out) == [(A, "alfa bravo charlie delta?"), (B, "Echo foxtrot.")]
    assert rep.snapped == 1 and rep.merged == 0
    assert out[0].t_end == out[0].words[-1].end and out[1].t_start == out[1].words[0].start
    assert [w.text for w in out[0].words] == ["alfa", "bravo", "charlie", "delta?"]


def test_snap_takes_words_up_to_a_comma_or_full_stop():
    first = seg(A, 0.0, "alfa", "bravo")
    second = seg(B, first.t_end, "charlie", "delta,", "echo", "Foxtrot.")
    out, rep = repair([first, second])
    assert texts(out) == [(A, "alfa bravo charlie delta,"), (B, "echo Foxtrot.")]
    assert rep.snapped == 1


def test_snap_counts_a_stretched_word_by_its_speech_not_its_timestamps():
    first = seg(A, 0.0, "alfa", "bravo")
    second = seg(B, first.t_end, ("charlie.", 1.4), "Delta", "echo")  # whisper stretched it
    out, _ = repair([first, second])
    assert out[0].text == "alfa bravo charlie."
    # three words of 0.5 s each are 1.2 s of capped speech (> SNAP_MAX_SPEECH_S): too long
    slow = seg(B, first.t_end, ("one", 0.5), ("two", 0.5), ("three.", 0.5), "Four", "five")
    out, rep = repair([first, slow])
    assert texts(out) == [(A, "alfa bravo"), (B, "one two three. Four five")] and rep.snapped == 0


def test_snap_needs_a_clause_end_within_four_words():
    first = seg(A, 0.0, "alfa", "bravo")
    far = seg(B, first.t_end, "one", "two", "three", "four", "five.", "Six", step=0.15)
    assert repair([first, far])[1].snapped == 0
    near = seg(B, first.t_end, "one", "two", "three", "four.", "Six", step=0.15)
    assert repair([first, near])[1].snapped == 1


def test_snap_does_not_cross_a_pause():
    first = seg(A, 0.0, "alfa", "bravo")
    late = seg(B, first.t_end + 0.8, "charlie.", "Delta", "echo")
    assert repair([first, late])[1].snapped == 0
    gappy = seg(B, first.t_end, "one", ("two", 0.2), "three.", "Four")
    ws = list(gappy.words)
    ws[1] = Word(ws[1].start + 0.7, ws[1].end + 0.7, "two")  # pause inside the moved words
    ws[2] = Word(ws[2].start + 0.7, ws[2].end + 0.7, "three.")
    ws[3] = Word(ws[3].start + 0.7, ws[3].end + 0.7, "Four")
    gappy = fz._with_words(gappy, ws)
    assert repair([first, gappy])[1].snapped == 0


def test_snap_needs_an_open_ending_and_a_lower_case_start():
    for end in ("bravo.", "bravo?", "bravo,", "bravo…"):
        first = seg(A, 0.0, "alfa", end)
        second = seg(B, first.t_end, "charlie.", "Delta", "echo")
        assert repair([first, second])[1].snapped == 0, end
    first = seg(A, 0.0, "alfa", "bravo")
    capital = seg(B, first.t_end, "Charlie.", "Delta", "echo")
    out, rep = repair([first, capital])
    assert texts(out) == [(A, "alfa bravo"), (B, "Charlie. Delta echo")] and rep.snapped == 0


def test_snap_never_moves_a_backchannel_or_a_whole_line():
    first = seg(A, 0.0, "alfa", "bravo")
    yeah = seg(B, first.t_end, "yeah,", "charlie", "delta.")
    assert repair([first, yeah])[1].snapped == 0
    whole = seg(B, first.t_end, "charlie.")
    assert repair([first, whole])[1].snapped == 0
    both = seg(B, first.t_end, "charlie", "delta,")
    assert repair([first, both])[1].snapped == 0  # would leave the speaker with nothing


def test_snap_ignores_a_change_without_a_clean_handover():
    first = seg(A, 0.0, "alfa", "bravo")
    # the second line began long before the first one ended: real overlapping speech
    overlap = seg(B, first.t_end - 0.9, "charlie.", "Delta", "echo")
    assert repair([first, overlap])[1].snapped == 0


def test_snap_back_gives_a_new_sentence_start_to_the_next_speaker():
    first = seg(A, 0.0, "alfa", "bravo.", "Charlie", "delta")
    second = seg(B, first.t_end, "echo", "foxtrot.")
    out, rep = repair([first, second])
    assert texts(out) == [(A, "alfa bravo."), (B, "Charlie delta echo foxtrot.")]
    assert rep.snapped == 1 and out[1].t_start == first.words[2].start


def test_snap_back_only_when_clearly_safe():
    base = [("alfa", 0.3), ("bravo.", 0.3)]

    def pair(*tail, second=("echo", "foxtrot.")):
        a = seg(A, 0.0, *base, *tail)
        return [a, seg(B, a.t_end, *second)]

    assert repair(pair("Charlie", "delta"))[1].snapped == 1
    assert repair(pair("charlie", "delta"))[1].snapped == 0  # no new capitalised sentence
    assert repair(pair("Charlie,", "delta"))[1].snapped == 0  # punctuation inside the tail
    assert repair(pair("Yeah", "okay"))[1].snapped == 0  # a backchannel is the speaker's own
    assert repair(pair("One", "two", "three", "four"))[1].snapped == 0  # too long a tail
    assert repair(pair("Charlie", "delta", second=("Echo", "foxtrot.")))[1].snapped == 0
    assert repair(pair("Charlie", "delta", second=("yes,", "foxtrot.")))[1].snapped == 0
    # no full stop before the tail: it is simply the middle of a sentence
    a = seg(A, 0.0, "alfa", "Bravo", "charlie")
    assert repair([a, seg(B, a.t_end, "delta", "echo.")])[1].snapped == 0


def test_snap_forward_wins_when_both_directions_would_do():
    first = seg(A, 0.0, "alfa.", "Bravo", "charlie")
    second = seg(B, first.t_end, "delta.", "Echo")
    out, _ = repair([first, second])
    assert texts(out) == [(A, "alfa. Bravo charlie delta."), (B, "Echo")]


# --------------------------------------------------------------------------- splices


def test_one_word_fragment_inside_a_sentence_is_merged():
    p = seg(A, 0.0, "alfa", "bravo")
    m = seg(B, p.t_end, "charlie")
    n = seg(A, m.t_end, "delta", "echo.")
    out, rep = repair([p, m, n])
    assert texts(out) == [(A, "alfa bravo charlie delta echo.")]
    assert rep.merged == 2 and rep.snapped == 0
    assert (out[0].t_start, out[0].t_end) == (p.t_start, n.t_end)
    assert [w.text for w in out[0].words] == ["alfa", "bravo", "charlie", "delta", "echo."]


def test_two_word_fragment_and_mean_confidence():
    p = seg(A, 0.0, "alfa", "bravo", lp=-0.2)
    m = seg(B, p.t_end + 0.2, "charlie", "delta")
    n = seg(A, m.t_end + 0.3, "echo", lp=-0.4)
    out, rep = repair([p, m, n])
    assert len(out) == 1 and rep.merged == 2
    assert abs(out[0].avg_logprob - (-0.3)) < 1e-9


def test_standalone_replies_are_kept():
    for fragment in ("Yeah.", "Okay.", "No?", "yeah", "mhm", "mm", "ja", "Precis", "nej"):
        p = seg(A, 0.0, "alfa", "bravo")
        m = seg(B, p.t_end, fragment)
        n = seg(A, m.t_end, "charlie", "delta.")
        out, rep = repair([p, m, n])
        assert len(out) == 3 and rep.merged == 0, fragment


def test_capitalised_fragment_without_a_full_stop_is_still_a_splice():
    p = seg(A, 0.0, "alfa", "bravo")
    m = seg(B, p.t_end, "Charlie")
    n = seg(A, m.t_end, "delta.")
    assert len(repair([p, m, n])[0]) == 1


def test_splice_negative_cases():
    def trio(m_words=("charlie",), gap=0.0, other=A, prev_tail="bravo", next_head="delta."):
        p = seg(A, 0.0, "alfa", prev_tail)
        m = seg(B, p.t_end + gap, *m_words)
        n = seg(other, m.t_end + gap, next_head, "echo")
        return [p, m, n]

    assert len(repair(trio())[0]) == 1  # control
    assert len(repair(trio(m_words=("one", "two", "three")))[0]) == 3  # too long a fragment
    assert len(repair(trio(gap=0.7))[0]) == 3  # pauses on both sides
    assert len(repair(trio(other=C))[0]) == 3  # the neighbours are not one speaker
    # between two sentences: the fragment is an interjection, not a piece of one
    assert len(repair(trio(prev_tail="bravo.", next_head="Delta"))[0]) == 3
    # ... but a lower-case continuation shows the sentence was cut
    assert len(repair(trio(prev_tail="bravo.", next_head="delta"))[0]) == 1


def test_splice_respects_the_length_cap():
    p = seg(A, 0.0, "alfa", ("bravo", 3.0))
    m = seg(B, p.t_end, "charlie")
    n = seg(A, m.t_end, "delta.")
    assert len(repair([p, m, n], max_s=2.0)[0]) == 3
    assert len(repair([p, m, n], max_s=20.0)[0]) == 1


def test_splice_chain_collapses_into_one_line():
    a1 = seg(A, 0.0, "alfa", "bravo")
    b1 = seg(B, a1.t_end, "charlie")
    a2 = seg(A, b1.t_end, "delta", "echo")
    b2 = seg(B, a2.t_end, "foxtrot")
    a3 = seg(A, b2.t_end, "golf.")
    out, rep = repair([a1, b1, a2, b2, a3])
    assert texts(out) == [(A, "alfa bravo charlie delta echo foxtrot golf.")]
    assert rep.merged == 4


# --------------------------------------------------------------------------- unfinished


def test_unfinished_sentence_of_one_speaker_is_joined_across_a_short_pause():
    first = seg(A, 0.0, "alfa", "bravo")
    second = seg(A, first.t_end + 0.2, "charlie", "delta.")
    out, rep = repair([first, second])
    assert texts(out) == [(A, "alfa bravo charlie delta.")] and rep.merged == 1
    longer = seg(A, first.t_end + 0.4, "charlie", "delta.")
    assert len(repair([first, longer])[0]) == 2
    done = seg(A, 0.0, "alfa", "bravo.")
    assert len(repair([done, seg(A, done.t_end + 0.1, "Charlie")])[0]) == 2
    other_stream = seg(A, first.t_end + 0.1, "charlie", source="loopback")
    assert len(repair([first, other_stream])[0]) == 2


# --------------------------------------------------------------------------- safety


def test_lines_without_words_or_with_unknown_speakers_are_left_alone():
    p = seg(A, 0.0, "alfa", "bravo")
    m = seg(B, p.t_end, "charlie")
    n = seg(A, m.t_end, "delta.")
    bare = replace(m, words=())
    assert len(repair([p, bare, n])[0]) == 3
    unknown = replace(m, speaker_id="live:4")
    assert len(repair([p, unknown, n])[0]) == 3
    first = seg(A, 0.0, "alfa", "bravo")
    second = seg("live:2", first.t_end, "charlie.", "Delta", "echo")
    assert repair([first, second])[1].snapped == 0


def test_user_corrected_lines_are_not_touched():
    p = seg(A, 0.0, "alfa", "bravo")
    m = seg(B, p.t_end, "charlie")
    n = seg(A, m.t_end, "delta.", "Echo")
    corrected = [("mic", m.t_start, m.t_end)]  # the user fixed the middle line
    assert len(repair([p, m, n], corrected)[0]) == 3
    assert len(repair([p, m, n], [("loopback", m.t_start, m.t_end)])[0]) == 1  # other stream
    assert len(repair([p, m, n], [("mic", 50.0, 60.0)])[0]) == 1  # elsewhere
    first = seg(A, 0.0, "alfa", "bravo")
    second = seg(B, first.t_end, "charlie.", "Delta", "echo")
    for span in ([("mic", 0.0, 0.5)], [("mic", second.t_start, second.t_end)]):
        out, rep = repair([first, second], span)
        assert rep.snapped == 0 and texts(out) == texts([first, second])
    # a brush against the edge of a correction is not "inside" it
    edge = [("mic", second.t_end - 0.05, second.t_end + 5.0)]
    assert repair([first, second], edge)[1].snapped == 1
    both = seg(A, 3.0, "foxtrot", "golf")
    assert len(repair([second, both], [("mic", both.t_start, both.t_end)])[0]) == 2


def test_protected_spans_come_from_reassign_json(tmp_path):
    session = tmp_path / "20260101-000000"
    session.mkdir()
    assert fz.protected_spans(session) == []
    labels.add_rules(session, [
        {"source": "mic", "t_start": 3.0, "t_end": 4.5, "ns": "final", "was": "S1",
         "to": {"name": "Dana"}},
        {"speaker": "S2", "from": 10.0, "to": {"name": "Dana"}},  # a whole-speaker rule
    ])
    assert fz.protected_spans(session) == [("mic", 3.0, 4.5)]


def test_the_result_is_ordered_and_streams_are_independent():
    mic_a = seg(A, 0.0, "alfa", "bravo")
    mic_b = seg(B, mic_a.t_end, "charlie.", "Delta", "echo")
    loop = seg(C, 0.4, "xray", "yankee.", source="loopback")
    out, rep = repair([mic_a, loop, mic_b])
    assert rep.snapped == 1
    assert [fl.t_start for fl in out] == sorted(fl.t_start for fl in out)
    assert [fl.source for fl in out].count("loopback") == 1


def test_repair_changes_nothing_else():
    lines = [seg(A, 0.0, "Alfa", "bravo."), seg(B, 1.0, "Charlie", "delta?"),
             seg(A, 2.0, "Echo.")]
    out, rep = repair(lines)
    assert out == lines and (rep.snapped, rep.merged) == (0, 0)


# --------------------------------------------------------------------------- seams


def test_a_full_stop_before_a_lower_case_word_is_dropped():
    line = seg(A, 0.0, "That", "is", "a", "good", "plan.", "at", "all.")
    out, rep = repair([line])
    assert out[0].text == "That is a good plan at all."
    assert [w.text for w in out[0].words][4] == "plan"
    assert out[0].words[4].start == line.words[4].start  # only the text changes
    assert rep.seams == 1


def test_seam_periods_spare_abbreviations_numbers_ellipses_and_other_marks():
    for tokens in (
        ("Use", "e.g.", "alfa", "here."), ("Ask", "Dr.", "bravo", "now."),
        ("Se", "t.ex.", "charlie", "nu."), ("Sprint", "3.", "delta", "starts."),
        ("Well...", "echo", "then."), ("Is", "it", "bad?", "foxtrot", "maybe."),
        ("Stop!", "golf", "now."), ("Hello.", "Hotel", "there."), ("Mr.", "india"),
        ("Owned", "by", "J.", "juliet", "today."),
    ):
        out, rep = repair([seg(A, 0.0, *tokens)])
        assert out[0].text == " ".join(tokens) and rep.seams == 0, tokens


def test_seam_periods_leave_protected_lines_alone():
    line = seg(A, 0.0, "That", "is", "good.", "at", "all.")
    out, rep = repair([line], protected=[("mic", 0.0, 2.0)])
    assert out[0].text == "That is good. at all." and rep.seams == 0


def test_seam_period_after_a_merge_is_found_too():
    # an unfinished sentence resumed in lower case joins the line; the stray stop is cleaned
    first = seg(A, 0.0, "That", "is", "good.", "at", "all")
    out, rep = repair([first, seg(A, first.t_end + 0.1, "really.")])
    assert out[0].text == "That is good at all really." and rep.seams == 1


# --------------------------------------------------------------------------- finalize


def test_finalize_records_the_counts_and_the_switch_turns_it_off(tmp_path):
    session = refined_session(tmp_path)
    res = fz.finalize_session(session, Config(), ProfileStore(), deps=no_audio_deps())
    meta = json.loads((session / "final.json").read_text(encoding="utf-8"))
    assert res.repairs is not None
    assert meta["line_repairs"] == {
        "snapped": res.repairs.snapped, "merged": res.repairs.merged, "seams": res.repairs.seams}

    off = replace(Config(), post=replace(Config().post, repair_lines=False))
    res = fz.finalize_session(session, off, ProfileStore(), deps=no_audio_deps())
    meta = json.loads((session / "final.json").read_text(encoding="utf-8"))
    assert res.repairs is None and meta["line_repairs"] is None


def test_the_repair_switch_is_on_by_default():
    assert Config().post.repair_lines is True
