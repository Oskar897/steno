"""`steno finalize`: the post-meeting pass over the kept audio.

The live transcript is written under time pressure: a 1.5 s window decides each speaker,
a VAD cut decides where speech starts, a small ASR model decides the words. Afterwards
there is time to do better, and this module does:

1. **Diarization**, by ``[post] diarization``:

   - ``fast`` (default): the live window embeddings (``windows.bin``) are clustered again
     with all windows at once (``steno.diarize.diarize_windows``): seconds, no audio needed,
     the accuracy of ``steno refine``.
   - ``thorough``: every kept stream goes through ``steno.diarize`` (pyannote
     segmentation-3.0 windows linked by CAM++ embeddings, clustered with Steno's spectral
     clustering and matched to enrolled profiles). Needs kept audio and takes about 0.1 x
     the audio length, but is much more accurate (AMI far-field: DER 18 % vs 31 %).
2. **ASR**, by ``[post] asr_mode``:

   - ``refined`` (default): the text the rolling refine worker wrote during the meeting
     (``revisions.jsonl``, see ``steno.refine``); no new ASR and no kept audio needed. A
     session without revisions that has kept audio falls back to ``longform``.
   - ``longform``: every kept stream is transcribed once as a whole with
     ``[post] asr_model`` (a large model is affordable that way: whole-recording decoding runs
     in batches of 30 s windows and sees whole sentences, where line-by-line decoding pads
     every clip to 30 s). The live lines are replaced by the new words; see "Echo" below.
   - ``selective``: live lines with a low average log-probability or a repetitive text (and
     every line with ``--full-asr``) are transcribed again one by one; the new text replaces
     the old only when it is not worse.
   - ``off``: the live draft words are kept.
   Afterwards, with kept audio, stretches where the diarization hears speech but the text
   has (almost) no words (a quiet far speaker) are decoded again after a level lift, see
   ``recover_lines`` (``[post] recover``).
3. **Words to speakers** (the WhisperX rule): each word goes to the speaker turn it overlaps
   most (partly overlapping turns of different speakers first meet at the middle of their
   overlap, a shorter turn inside a longer one wins its own span, a word shorter than 50 ms
   follows its neighbour), consecutive words of one speaker become a line. Sessions recorded
   before word timestamps were stored get approximate word times (spread over the line by
   length).
3b. **Line repair** (``[post] repair_lines``, ``repair_lines``): a speaker change that the
   diarization put a word or two off is moved to the sentence boundary, and a one- or two-word
   fragment inside the other speaker's sentence is merged into it. Lines the user corrected
   by hand (``reassign.json``) are never touched.
4. **Names**: a cluster that the user named with ``steno name`` keeps that name (locked,
   by time overlap with the live lines that carried it); enrolled people matched by voice
   keep theirs; the rest are "Speaker N" in order of first appearance. Final speaker ids
   (``S<n>``, ``P:<profile id>``) are a new namespace, separate from the live ids.
5. Output, all new files (``transcript.jsonl`` is never touched): ``final.jsonl`` (schema v1
   with ``final: true``), ``final.md``, ``final.json`` (speakers, parameters, counts).

Echo (longform only). The live pipeline drops microphone utterances that are just the
loopback audio leaking into the mic and writes nothing about them, so a whole-file
transcription of ``audio-mic.flac`` would bring that text back as duplicates of the remote
side. The rule (``drop_echo_words``): a mic word is kept when it lies inside a live mic line
(+- ``ECHO_PAD_S``; the live pass judged that speech real) or when no loopback speech is
going on at that time; otherwise (it overlaps loopback speech and the live pass kept no mic
line there) it is dropped. Loopback speech is the union of the live loopback lines and the
new loopback words. Applies only when the session has both streams and ``[echo]`` is enabled.

Heavy collaborators (models, audio decoding, the ASR backend) are injected through
``Deps`` so the logic can be tested with synthetic fakes.
"""

from __future__ import annotations

import logging
import time
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from steno import __version__, labels, participants, transcript
from steno.asr import AsrResult, LongSegment
from steno.config import ASR_MODES, Config
from steno.diarize import (
    DiarizationResult,
    DiarizeParams,
    SpeakerTurn,
    StreamStats,
    diarize_windows,
    extract_stream,
    resolve,
)
from steno.language import DEFAULT_MODE, LanguageTimeline, mode_of
from steno.profiles import ProfileStore, SessionWindows, now_iso
from steno.segmentation import SAMPLE_RATE
from steno.speakers import ProfileMatcher
from steno.transcript import META_NAME, Segment, atomic_write_text, format_line
from steno.windows import Word

log = logging.getLogger(__name__)

FINAL_NAME = "final.jsonl"
FINAL_MARKDOWN_NAME = "final.md"
FINAL_META_NAME = "final.json"
MIN_REASR_S = 0.6  # shorter live lines are not worth transcribing again
REASR_PAD_S = 0.1
MAX_MERGED_S = 20.0  # joined same-speaker lines never get longer than this
NAME_MIN_S = 2.0  # seconds of overlap a cluster needs before it inherits a live name
ECHO_PAD_S = 0.4  # a mic word this close to a live mic line still counts as inside it
MIN_WORD_S = 0.05  # a word shorter than this (whisper sometimes gives start == end) has no
# trustworthy overlap with any turn: it takes the speaker of the neighbouring word
RECOVER_WINDOW_S = 4.0  # sparse-text detection looks at turn speech in windows of about this
RECOVER_PAD_S = 0.3  # context decoded around a recovered stretch (its words are cut back)
RECOVER_CHUNK_S = 25.0  # a recovered stretch is decoded in pieces of at most this
RECOVER_MAX_WORDS_PER_S = 8.0  # more than this in a recovered stretch is a babbling loop
NO_SPEECH_MAX = 0.6  # whisper's own threshold: "probably not speech" ...

Progress = Callable[[str, int, int], None]


class FinalizeError(ValueError):
    """User-facing problem (nothing was written)."""


# --------------------------------------------------------------------------- live lines


@dataclass
class Line:
    """One live transcript line while it is being repaired."""

    seq: int
    source: str
    t_start: float
    t_end: float
    text: str
    lang: str
    words: list[Word] | None = None  # None: no word timestamps were stored
    avg_logprob: float | None = None
    redone: bool = False

    @classmethod
    def from_segment(cls, seg: Segment) -> Line:
        words = [Word(a, b, w) for a, b, w in seg.words] if seg.words else None
        return cls(seg.seq, seg.source, seg.t_start, seg.t_end, seg.text, seg.lang, words,
                   seg.avg_logprob)


def approximate_words(text: str, t_start: float, t_end: float) -> list[Word]:
    """Word times for a line without timestamps: spread over the line, weighted by length."""
    tokens = text.split()
    if not tokens:
        return []
    weights = np.array([len(t) + 1 for t in tokens], dtype=np.float64)
    share = np.concatenate([[0.0], np.cumsum(weights)]) / weights.sum()
    edges = t_start + (t_end - t_start) * share
    return [Word(float(edges[i]), float(edges[i + 1]), t) for i, t in enumerate(tokens)]


def line_words(line: Line) -> list[Word]:
    return line.words if line.words else approximate_words(line.text, line.t_start, line.t_end)


def compression_ratio(text: str) -> float:
    """UTF-8 bytes / zlib bytes: whisper's repetition test (loops compress extremely well)."""
    raw = text.encode("utf-8")
    return len(raw) / max(len(zlib.compress(raw)), 1) if raw else 0.0


def is_low_confidence(
    line: Line, min_logprob: float = -0.7, max_compression: float = 2.4
) -> bool:
    if line.avg_logprob is not None and line.avg_logprob < min_logprob:
        return True
    return len(line.text) >= 24 and compression_ratio(line.text) > max_compression


def accept_reasr(
    line: Line, new: AsrResult, *, full: bool, min_logprob: float, max_compression: float
) -> bool:
    """Replace the live text only when the new one is not worse.

    Empty or looping output is never accepted. With a known live confidence the new
    log-probability must not be lower (``--full-asr`` over lines whose live confidence was
    never stored accepts every sane result).
    """
    if not new.text.strip(" .,!?-…") or not new.words:
        return False
    if len(new.text) >= 24 and compression_ratio(new.text) > max_compression:
        return False
    if new.avg_logprob is None or line.avg_logprob is None:
        return full or is_low_confidence(line, min_logprob, max_compression)
    return new.avg_logprob >= line.avg_logprob


def clip_words(words: Sequence[Word], lo: float, hi: float) -> list[Word]:
    """Words whose midpoint lies in ``[lo, hi]`` (drops neighbouring speech cut in by padding)."""
    return [w for w in words if lo <= (w.start + w.end) / 2 <= hi]


# --------------------------------------------------------------------------- words -> turns


@dataclass(frozen=True)
class FinalLine:
    source: str
    t_start: float
    t_end: float
    speaker_id: str  # final id, e.g. "S1" or "P:1a2b3c4d"; "live:<seq>" = no turn found
    text: str
    lang: str
    avg_logprob: float | None = None
    words: tuple[Word, ...] = ()


def resolve_turn_overlaps(
    turns: Sequence[tuple[float, float, str]]
) -> list[tuple[float, float, str]]:
    """Make partially overlapping turns of different speakers meet at the overlap's midpoint.

    Stitched diarization windows overlap by a second or two at a handover (A 55.5-64.4, B
    62.3-65.1); every word in the overlap would otherwise go to whoever comes first. The
    earlier turn now ends and the later one starts in the middle of the overlap. A turn fully
    inside another one (an interjection) is left alone; ``assign_line_words`` lets the
    shorter turn win inside its span. Turns of one speaker are never touched.
    """
    out = [list(t) for t in sorted(turns)]
    for _ in range(4):  # a cut can expose a new partial overlap further along
        changed = False
        for i, first in enumerate(out):
            for second in out[i + 1 :]:
                if second[0] >= first[1]:
                    break
                if (
                    first[2] != second[2]
                    and first[0] < second[0] < first[1] < second[1]  # partial, not contained
                ):
                    mid = (second[0] + first[1]) / 2
                    first[1] = second[0] = mid
                    changed = True
        out.sort()
        if not changed:
            break
    return [(a, b, sid) for a, b, sid in out]


def assign_line_words(
    words: Sequence[Word], turns: Sequence[tuple[float, float, str]], reach_s: float = 1.5
) -> list[tuple[str, list[Word]]]:
    """Group a line's words by speaker: ``[(speaker id, words), ...]`` in time order.

    Every word goes to the turn it overlaps most (the WhisperX rule; on a tie the shorter turn,
    so an interjection inside a longer turn wins its own words); a word in a gap goes to the
    nearest turn within ``reach_s``, and a word with no turn that close gets the id ``""``.
    A word shorter than ``MIN_WORD_S`` takes the id of the word before it in the line (of the
    next one when it is the first). Consecutive words with the same id form one group.
    """
    if not words:
        return []
    lo, hi = words[0].start - reach_s, words[-1].end + reach_s
    near = [t for t in turns if t[1] >= lo and t[0] <= hi]

    def lookup(w: Word) -> str:
        best, best_ov, best_len = "", 0.0, 0.0
        for a, b, sid in near:
            ov = min(w.end, b) - max(w.start, a)
            if ov > best_ov + 1e-9 or (abs(ov - best_ov) <= 1e-9 and ov > 0 and b - a < best_len):
                best, best_ov, best_len = sid, ov, b - a
        if not best:
            mid = (w.start + w.end) / 2
            dist = min(
                ((max(a - mid, mid - b, 0.0), sid) for a, b, sid in near),
                default=(np.inf, ""),
            )
            best = dist[1] if dist[0] <= reach_s else ""
        return best

    ids: list[str | None] = [
        None if w.end - w.start < MIN_WORD_S else lookup(w) for w in words
    ]
    for i in range(1, len(ids)):  # a very short word follows the word before it ...
        if ids[i] is None:
            ids[i] = ids[i - 1]
    for i in range(len(ids) - 2, -1, -1):  # ... or, at the start of the line, the one after it
        if ids[i] is None:
            ids[i] = ids[i + 1]
    groups: list[tuple[str, list[Word]]] = []
    for w, sid in zip(words, ids, strict=True):
        best = lookup(w) if sid is None else sid  # every word is very short: look it up anyway
        if groups and groups[-1][0] == best:
            groups[-1][1].append(w)
        else:
            groups.append((best, [w]))
    return groups


def build_final_lines(
    lines: Sequence[Line], turns_by_stream: dict[str, list[tuple[float, float, str]]]
) -> list[FinalLine]:
    """Split every live line at speaker changes (see ``assign_line_words``), time-ordered.

    Words that no final turn explains keep the speaker id ``live:<seq>`` (the live line they
    came from), so that no text is lost; the caller resolves it to the live label.
    """
    out: list[FinalLine] = []
    resolved = {name: resolve_turn_overlaps(t) for name, t in turns_by_stream.items()}
    for line in lines:
        words = line_words(line)
        turns = resolved.get(line.source, [])
        for sid, group in assign_line_words(words, turns):
            exact = bool(line.words)
            out.append(
                FinalLine(
                    line.source,
                    group[0].start if exact else max(line.t_start, group[0].start),
                    group[-1].end if exact else min(line.t_end, group[-1].end),
                    sid or f"live:{line.seq}",
                    " ".join(w.text for w in group),
                    line.lang,
                    line.avg_logprob,
                    tuple(group) if exact else (),
                )
            )
    out.sort(key=lambda fl: (fl.t_start, fl.t_end))
    return out


def merge_lines(
    lines: Sequence[FinalLine], gap_s: float, max_s: float = MAX_MERGED_S
) -> list[FinalLine]:
    """Join consecutive lines of one speaker on one stream when the pause is short."""
    out: list[FinalLine] = []
    for fl in lines:
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.source == fl.source
            and prev.speaker_id == fl.speaker_id
            and fl.t_start - prev.t_end <= gap_s
            and fl.t_end - prev.t_start <= max_s
        ):
            lp = [x for x in (prev.avg_logprob, fl.avg_logprob) if x is not None]
            out[-1] = replace(
                prev,
                t_end=max(prev.t_end, fl.t_end),
                text=f"{prev.text} {fl.text}",
                avg_logprob=float(np.mean(lp)) if lp else None,
                words=prev.words + fl.words,
            )
        else:
            out.append(fl)
    return out


# --------------------------------------------------------------------------- line repair

TERMINAL_PUNCT = (".", "?", "!", "…")
CLAUSE_PUNCT = TERMINAL_PUNCT + (",", ";", ":")
BACKCHANNELS = frozenset({
    "yeah", "yes", "ok", "okay", "mm", "mhm", "hm", "hmm", "uh-huh", "aha", "ja", "nej",
    "precis", "exakt",
})  # a reply of these words alone is its own turn, never a splice into somebody's sentence
REPAIR_MAX_GAP_S = 0.5  # words are never moved or merged across a pause longer than this
SNAP_MAX_WORDS = 4  # the sentence-boundary snap moves at most this many words
SNAP_MAX_SPEECH_S = 0.8  # ... that take at most this long to say (see SNAP_WORD_CAP_S)
SNAP_WORD_CAP_S = 0.4  # whisper stretches a word over the pause after it (a one-syllable word
# gets 0.9 s, a stray one 2 s), so each word counts for at most this much speech
SANDWICH_MAX_WORDS = 2  # a fragment this short between two lines of one other speaker is a splice
REPAIR_MERGE_GAP_S = 0.3  # same-speaker lines this close, the first without a full stop, join
PROTECT_MIN_OVERLAP_S = 0.15  # a line this much inside a user correction is left alone


@dataclass
class RepairReport:
    snapped: int = 0  # speaker changes moved to a sentence boundary
    merged: int = 0  # lines absorbed into a neighbour (splices and unfinished sentences)
    seams: int = 0  # stray full stops inside a line removed (``drop_seam_periods``)


ABBREVIATIONS = frozenset({
    "dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc", "inc", "ltd", "jr", "sr", "approx",
    "osv", "dvs", "mfl", "ca", "kl", "nr", "fr", "tel", "ex",
})  # a full stop after these is no sentence end, so a lower-case word may follow


def _seam_period(word: str, nxt: str) -> bool:
    """``word`` ends in a lone full stop, ``nxt`` starts lower-case, and ``word`` is no
    abbreviation, initial or number: the full stop is a seam artefact (``drop_seam_periods``)."""
    if not (word.endswith(".") and starts_lower(nxt)):
        return False
    core = word[:-1]
    return (len(core) > 1 and core[-1].isalpha() and "." not in core
            and core.casefold() not in ABBREVIATIONS)


def drop_seam_periods(fl: FinalLine) -> tuple[FinalLine, int]:
    """Remove a full stop that is followed by a lower-case word in the same line.

    Where the texts of two refine windows meet, a line can read "...a bad idea. at all.":
    a sentence end that the next window's words contradict. Only ``.`` is dropped (not ``...``,
    ``?``, ``!``, abbreviations such as ``e.g.`` / ``t.ex.`` / ``Dr.``, initials or numbers).
    Returns the line and the number of full stops removed.
    """
    ws = fl.words
    bad = [i for i in range(len(ws) - 1) if _seam_period(ws[i].text, ws[i + 1].text)]
    if not bad:
        return fl, 0
    fixed = list(ws)
    for i in bad:
        fixed[i] = replace(ws[i], text=ws[i].text[:-1])
    return replace(fl, text=" ".join(w.text for w in fixed), words=tuple(fixed)), len(bad)


def ends_sentence(text: str) -> bool:
    """The text ends in terminal punctuation (. ? ! …), closing quotes and brackets ignored."""
    return text.rstrip("\"'”’)]}»").endswith(TERMINAL_PUNCT)


def ends_open(text: str) -> bool:
    """The text ends in a letter or digit: nothing, not even a comma, closes it."""
    bare = text.rstrip("\"'”’)]}»")
    return bool(bare) and bare[-1].isalnum()


def _ends_clause(text: str) -> bool:
    return text.rstrip("\"'”’)]}»").endswith(CLAUSE_PUNCT)


def _first_letter(text: str) -> str:
    return text.lstrip("\"'“‘([{«")[:1]


def starts_lower(text: str) -> bool:
    c = _first_letter(text)
    return c.isalpha() and c.islower()


def starts_upper(text: str) -> bool:
    c = _first_letter(text)
    return c.isalpha() and c.isupper()


def is_backchannel(words: Sequence[Word]) -> bool:
    """Every word is a backchannel token (``BACKCHANNELS``), punctuation and case ignored."""
    return bool(words) and all(
        w.text.strip(" .,!?…-\"'").casefold() in BACKCHANNELS for w in words
    )


def _speech_s(words: Sequence[Word]) -> float:
    return sum(min(max(w.end - w.start, 0.0), SNAP_WORD_CAP_S) for w in words)


def _chain_ok(words: Sequence[Word], gap_s: float = REPAIR_MAX_GAP_S) -> bool:
    """No pause over ``gap_s`` between consecutive words."""
    return all(b.start - a.end <= gap_s for a, b in zip(words, words[1:], strict=False))


def protected_spans(session_dir: Path) -> list[tuple[str, float, float]]:
    """``(source, t_start, t_end)`` of every line the user corrected ("Who is this?")."""
    return [(r["source"], r["t_start"], r["t_end"])
            for r in labels.read_rules(session_dir) if "source" in r]


def _is_protected(fl: FinalLine, spans: Sequence[tuple[str, float, float]]) -> bool:
    dur = fl.t_end - fl.t_start
    for source, a, b in spans:
        if source != fl.source:
            continue
        ov = min(b, fl.t_end) - max(a, fl.t_start)
        if ov > PROTECT_MIN_OVERLAP_S or (ov > 0 and ov > 0.5 * dur):
            return True
    return False


def _with_words(fl: FinalLine, words: Sequence[Word]) -> FinalLine:
    return replace(fl, t_start=words[0].start, t_end=words[-1].end,
                   text=" ".join(w.text for w in words), words=tuple(words))


def _join(parts: Sequence[FinalLine]) -> FinalLine:
    """One line from consecutive lines of a speaker (text in line order, not by timestamp)."""
    lp = [p.avg_logprob for p in parts if p.avg_logprob is not None]
    return replace(
        parts[0],
        t_start=min(p.t_start for p in parts),
        t_end=max(p.t_end for p in parts),
        text=" ".join(p.text for p in parts),
        avg_logprob=float(np.mean(lp)) if lp else None,
        words=tuple(w for p in parts for w in p.words),
    )


def _repairable(*parts: FinalLine, protected: Sequence[tuple[str, float, float]]) -> bool:
    """Lines with word times, a known speaker and no user correction may be repaired."""
    return all(
        p.words and not p.speaker_id.startswith("live:") and not _is_protected(p, protected)
        for p in parts
    )


def _is_splice(prev: FinalLine, frag: FinalLine, nxt: FinalLine, max_s: float) -> bool:
    """``frag`` (1-2 words of one speaker) sits inside a sentence of the other speaker."""
    if not (prev.speaker_id == nxt.speaker_id != frag.speaker_id):
        return False
    if len(frag.words) > SANDWICH_MAX_WORDS or nxt.t_end - prev.t_start > max_s:
        return False
    if (abs(frag.t_start - prev.t_end) > REPAIR_MAX_GAP_S
            or abs(nxt.t_start - frag.t_end) > REPAIR_MAX_GAP_S):
        return False
    if is_backchannel(frag.words) or (starts_upper(frag.text) and ends_sentence(frag.text)):
        return False  # "Yeah." / "No.": an answer, not a piece of the other's sentence
    return not ends_sentence(prev.text) or starts_lower(nxt.text)


def _snap_forward(first: FinalLine, second: FinalLine) -> tuple[FinalLine, FinalLine] | None:
    """``first`` stops mid-sentence and ``second`` starts lower-case: its leading words, up to
    the first one that closes a clause, finish ``first``'s sentence."""
    if not (ends_open(first.text) and starts_lower(second.text)):
        return None
    ws = second.words
    if abs(ws[0].start - first.words[-1].end) > REPAIR_MAX_GAP_S:
        return None
    for k, w in enumerate(ws[:SNAP_MAX_WORDS], start=1):
        if not _ends_clause(w.text):
            continue
        block = ws[:k]
        if (k >= len(ws) or is_backchannel(block) or not _chain_ok(block)
                or _speech_s(block) > SNAP_MAX_SPEECH_S):
            return None
        return (_with_words(first, first.words + tuple(block)), _with_words(second, ws[k:]))
    return None


def _snap_backward(first: FinalLine, second: FinalLine) -> tuple[FinalLine, FinalLine] | None:
    """``second`` starts lower-case after ``first`` stopped mid-sentence, and ``first`` ends in
    the first words of a new capitalised sentence: those words belong to ``second``."""
    ws = first.words
    if not (ends_open(first.text) and starts_lower(second.text)):
        return None
    if is_backchannel(second.words[:1]):
        return None
    cut = next((i for i in range(len(ws) - 1, -1, -1) if ends_sentence(ws[i].text)), None)
    if cut is None or len(ws) - cut - 1 > SNAP_MAX_WORDS - 1:
        return None
    tail = ws[cut + 1 :]
    if (not tail or not starts_upper(tail[0].text) or is_backchannel(tail)
            or any(_ends_clause(w.text) for w in tail) or not _chain_ok(tail)
            or abs(second.words[0].start - tail[-1].end) > REPAIR_MAX_GAP_S
            or _speech_s(tail) > SNAP_MAX_SPEECH_S):
        return None
    return (_with_words(first, ws[: cut + 1]), _with_words(second, tail + second.words))


def _repair_stream(
    lines: list[FinalLine], protected: Sequence[tuple[str, float, float]],
    max_s: float, unfinished_gap_s: float, report: RepairReport,
) -> list[FinalLine]:
    # 1. splices: a 1-2 word fragment inside the other speaker's sentence
    out: list[FinalLine] = []
    i = 0
    while i < len(lines):
        if (
            out and i + 1 < len(lines)
            and _repairable(out[-1], lines[i], lines[i + 1], protected=protected)
            and _is_splice(out[-1], lines[i], lines[i + 1], max_s)
        ):
            out[-1] = _join([out[-1], lines[i], lines[i + 1]])
            report.merged += 2
            i += 2
        else:
            out.append(lines[i])
            i += 1
    # 2. speaker changes inside a sentence move to the sentence boundary
    for i in range(1, len(out)):
        a, b = out[i - 1], out[i]
        if a.speaker_id == b.speaker_id or not _repairable(a, b, protected=protected):
            continue
        moved = _snap_forward(a, b) or _snap_backward(a, b)
        if moved is not None:
            out[i - 1], out[i] = moved
            report.snapped += 1
    # 3. an unfinished sentence of one speaker, resumed at once
    final: list[FinalLine] = []
    for fl in out:
        prev = final[-1] if final else None
        if (
            prev is not None and prev.speaker_id == fl.speaker_id
            and _repairable(prev, fl, protected=protected)
            and not ends_sentence(prev.text) and fl.t_start - prev.t_end < unfinished_gap_s
            and fl.t_end - prev.t_start <= max_s
        ):
            final[-1] = _join([prev, fl])
            report.merged += 1
        else:
            final.append(fl)
    # 4. a full stop inside a line, before a lower-case word (where two refine windows meet)
    for i, fl in enumerate(final):
        if _repairable(fl, protected=protected):
            final[i], n = drop_seam_periods(fl)
            report.seams += n
    return final


def repair_lines(
    lines: Sequence[FinalLine],
    protected: Sequence[tuple[str, float, float]] = (),
    max_s: float = MAX_MERGED_S,
    unfinished_gap_s: float = REPAIR_MERGE_GAP_S,
) -> tuple[list[FinalLine], RepairReport]:
    """Fix speaker changes the diarization put a word or two off (after words have speakers).

    Each stream is repaired on its own; lines without word times, with an unknown speaker or
    inside a ``protected`` span (the user's corrections, ``protected_spans``) are never touched.
    In order:

    1. *Splice*: a fragment of 1-2 words whose neighbours on both sides are the same other
       speaker, within ``REPAIR_MAX_GAP_S``, joins them into one line ("Do you" / "think" /
       "it's a bad idea" from two speakers) unless it is a standalone reply (capitalised and
       ending in terminal punctuation, or only backchannel tokens: "Yeah.", "mhm").
    2. *Snap*: at a speaker change where the earlier line ends without any punctuation and the
       later one starts lower-case, the later line's leading words up to the first that ends
       a clause (``.?!…,;:``) go back to the earlier speaker (at most ``SNAP_MAX_WORDS`` words
       and ``SNAP_MAX_SPEECH_S`` of speech, no pause over ``REPAIR_MAX_GAP_S``; never a lone
       backchannel, never the whole later line). Failing that, trailing words of the earlier
       line that open a capitalised sentence after a full stop move to the later speaker.
    3. *Unfinished*: lines of one speaker closer than ``unfinished_gap_s``, the first not
       ending in terminal punctuation, are joined (``merge_lines`` usually did it already).
    4. *Seams*: a word ending in a lone full stop followed by a lower-case word in the same line
       loses the full stop (``drop_seam_periods``; abbreviations, initials and numbers keep it).
    """
    report = RepairReport()
    by_source: dict[str, list[FinalLine]] = {}
    for fl in lines:
        by_source.setdefault(fl.source, []).append(fl)
    out: list[FinalLine] = []
    for source_lines in by_source.values():
        out.extend(_repair_stream(source_lines, protected, max_s, unfinished_gap_s, report))
    out.sort(key=lambda fl: (fl.t_start, fl.t_end))
    return out, report


# --------------------------------------------------------------------------- longform ASR


def merge_spans(
    spans: Sequence[tuple[float, float]], pad: float = 0.0
) -> list[tuple[float, float]]:
    """Sorted, merged ``(start, end)`` spans, each widened by ``pad`` on both sides."""
    out: list[tuple[float, float]] = []
    for a, b in sorted((a - pad, b + pad) for a, b in spans if b >= a):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _inside(t: float, spans: Sequence[tuple[float, float]]) -> bool:
    return any(a <= t <= b for a, b in spans)


def drop_echo_words(
    words: Sequence[Word],
    live_mic: Sequence[tuple[float, float]],
    loopback: Sequence[tuple[float, float]],
    pad: float = ECHO_PAD_S,
) -> tuple[list[Word], list[Word]]:
    """Split mic words into ``(kept, echo)`` (see "Echo" in the module docstring).

    ``live_mic`` / ``loopback`` are the time spans of the live mic lines and of the loopback
    speech. A word is judged by its midpoint.
    """
    inside_live = merge_spans(live_mic, pad)
    loud = merge_spans(loopback)
    kept: list[Word] = []
    echo: list[Word] = []
    for w in words:
        mid = (w.start + w.end) / 2
        if _inside(mid, inside_live) or not _inside(mid, loud):
            kept.append(w)
        else:
            echo.append(w)
    return kept, echo


def split_long_words(words: Sequence[Word], max_s: float = MAX_MERGED_S) -> list[list[Word]]:
    """Cut a word run longer than ``max_s`` at its longest pauses (recursively)."""
    if len(words) < 2 or words[-1].end - words[0].start <= max_s:
        return [list(words)] if words else []
    i = max(range(len(words) - 1), key=lambda k: words[k + 1].start - words[k].end)
    return split_long_words(words[: i + 1], max_s) + split_long_words(words[i + 1 :], max_s)


def segments_to_lines(
    segments: Sequence[LongSegment], source: str, lang: str, offset: float,
    max_compression: float = 2.4,
) -> list[Line]:
    """Long-form model segments -> ``Line`` objects in session time (``seq`` still 0).

    Looping segments (hallucinations) and segments without words are dropped.
    """
    out: list[Line] = []
    for seg in segments:
        text = " ".join(w.text for w in seg.words)
        if not seg.words or not text.strip(" .,!?-…"):
            continue
        if len(text) >= 24 and compression_ratio(text) > max_compression:
            log.warning("Dropped a looping long-form segment at %.1fs on %s", seg.start, source)
            continue
        shifted = [Word(w.start + offset, w.end + offset, w.text) for w in seg.words]
        for part in split_long_words(shifted):
            out.append(
                Line(0, source, part[0].start, part[-1].end, " ".join(w.text for w in part),
                     lang, part, seg.avg_logprob, redone=True)
            )
    return out


def nearest_live_seq(line: Line, live: Sequence[Line], reach_s: float = 2.0) -> int:
    """``seq`` of the live line (same stream) overlapping ``line`` most, else the closest one
    within ``reach_s``, else 0. Only used to find a label for words no final turn explains."""
    best, best_key = 0, (-1.0, -np.inf)
    for other in live:
        if other.source != line.source:
            continue
        ov = min(line.t_end, other.t_end) - max(line.t_start, other.t_start)
        gap = max(other.t_start - line.t_end, line.t_start - other.t_end, 0.0)
        if ov <= 0 and gap > reach_s:
            continue
        key = (max(ov, 0.0), -gap)
        if key > best_key:
            best, best_key = other.seq, key
    return best


def restrict_line(line: Line, kept: Sequence[Word]) -> list[Line]:
    """``line`` reduced to the ``kept`` words, cut where words were removed in the middle."""
    own = line.words or []
    if len(kept) == len(own):
        return [line]
    pos = {id(w): i for i, w in enumerate(own)}
    runs: list[list[Word]] = []
    for w in kept:
        if runs and pos[id(w)] == pos[id(runs[-1][-1])] + 1:
            runs[-1].append(w)
        else:
            runs.append([w])
    return [
        replace(line, t_start=r[0].start, t_end=r[-1].end, text=" ".join(w.text for w in r),
                words=r)
        for r in runs
    ]


@dataclass
class LongformReport:
    lines: int = 0
    words: int = 0
    echo_dropped: int = 0  # mic words removed by the echo rule
    fallback: list[str] = field(default_factory=list)  # streams that kept their live lines
    seconds: float = 0.0


def longform_lines(
    audio: dict[str, np.ndarray],
    origins: dict[str, float],
    live: Sequence[Line],
    transcriber: Any,
    *,
    batch_size: int,
    beam_size: int,
    max_compression: float = 2.4,
    echo_enabled: bool = True,
    detect_english: bool = False,
    progress: Progress | None = None,
) -> tuple[list[Line], LongformReport]:
    """Transcribe every kept stream once and return the lines that replace the live ones.

    Streams without kept audio keep their live lines; so does a stream the long-form pass
    could not transcribe (error) or found no speech in while the live pass did (the live
    lines are then the better bet). Loopback goes first: its words (with the live loopback
    lines) tell the echo rule when the remote side was talking.
    """
    report = LongformReport()
    t_begin = time.perf_counter()
    fn = getattr(transcriber, "transcribe_longform", None)
    if fn is None:
        raise FinalizeError(
            'this ASR backend has no long-form mode; set [post] asr_mode = "selective" or "off"'
        )
    live_by: dict[str, list[Line]] = {}
    for ln in live:
        live_by.setdefault(ln.source, []).append(ln)
    result: dict[str, list[Line]] = {}
    for name in sorted(audio, key=lambda n: (n != "loopback", n)):
        label = f"transcribing {name} (s)"

        def tick(done: float, total: float, label: str = label) -> None:
            _say(progress, label, int(done), int(total))

        _say(progress, label, 0, int(len(audio[name]) / SAMPLE_RATE))
        try:
            extra = {"detect_english": True} if detect_english else {}
            if getattr(transcriber, "routes_language", False):  # decode by language and time
                extra["start_s"] = origins.get(name, 0.0)
            segs, lang = fn(audio[name], batch_size=batch_size, beam_size=beam_size,
                            progress=tick, **extra)
        except Exception:
            log.exception("Long-form transcription of %s failed; keeping its live lines", name)
            report.fallback.append(name)
            continue
        new = segments_to_lines(segs, name, lang, origins.get(name, 0.0), max_compression)
        if not new and live_by.get(name):
            log.warning("Long-form pass found no speech on %s; keeping its live lines", name)
            report.fallback.append(name)
            continue
        result[name] = new
    if echo_enabled and {"mic", "loopback"} <= set(audio) and "mic" in result:
        loop_spans = [(ln.t_start, ln.t_end) for ln in result.get("loopback", [])]
        loop_spans += [(ln.t_start, ln.t_end) for ln in live_by.get("loopback", [])]
        live_mic = [(ln.t_start, ln.t_end) for ln in live_by.get("mic", [])]
        mic: list[Line] = []
        for ln in result["mic"]:
            kept, echo = drop_echo_words(ln.words or [], live_mic, loop_spans)
            report.echo_dropped += len(echo)
            mic.extend(restrict_line(ln, kept))
        result["mic"] = mic
    out: list[Line] = []
    for name in sorted({ln.source for ln in live} | set(result)):
        if name in result:
            for ln in result[name]:
                out.append(replace(ln, seq=nearest_live_seq(ln, live_by.get(name, []))))
                report.lines += 1
                report.words += len(ln.words or [])
        else:
            out.extend(live_by.get(name, []))
    out.sort(key=lambda ln: (ln.t_start, ln.t_end))
    report.seconds = time.perf_counter() - t_begin
    return out, report


# --------------------------------------------------------------------------- quiet speech


@dataclass
class RecoveryReport:
    stretches: int = 0  # pieces of sparse stretches that gave accepted words
    words: int = 0  # words that came out and were added
    found: int = 0  # stretches with turn speech and (almost) no words
    note: str | None = None  # why nothing (or not everything) was done
    seconds: float = 0.0


def find_sparse_stretches(
    turns: Sequence[tuple[float, float, str]],
    words: Sequence[Word],
    min_speech_s: float,
    min_words_per_s: float,
    window_s: float = RECOVER_WINDOW_S,
) -> list[tuple[float, float]]:
    """Stretches of one stream where the diarization hears speech but the text has few words.

    The union of the turns is cut into windows of about ``window_s``; a window is sparse when
    it has fewer words (by midpoint) than ``min_words_per_s`` per second of its turn speech.
    Neighbouring sparse windows are joined, and joined stretches under ``min_speech_s`` seconds
    are ignored.
    """
    mids = np.array(sorted((w.start + w.end) / 2 for w in words), dtype=np.float64)
    sparse: list[tuple[float, float]] = []
    for a, b in merge_spans([(t[0], t[1]) for t in turns]):
        n = max(1, int((b - a) / window_s))
        edges = np.linspace(a, b, n + 1)
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            count = int(np.searchsorted(mids, hi, "left") - np.searchsorted(mids, lo, "left"))
            if hi - lo >= min_speech_s * 0.5 and count < (hi - lo) * min_words_per_s:
                sparse.append((float(lo), float(hi)))
    out: list[tuple[float, float]] = []
    for lo, hi in sparse:
        if out and lo <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], hi)
        else:
            out.append((lo, hi))
    return [(a, b) for a, b in out if b - a >= min_speech_s]


def accept_recovered(
    res: AsrResult, span_s: float, *, max_compression: float, min_logprob: float,
    nospeech_logprob: float,
) -> bool:
    """The hallucination guards for text decoded from a stretch the first pass left empty.

    Re-decoding noise is what such a pass is most likely to produce, so a result must have
    words, must not loop (compression ratio), must not be an implausible word rate, must
    not be low-confidence (average log-probability) and must not be flagged by the model as
    probably not speech while only moderately confident (Whisper's own rule).
    """
    text = res.text.strip()
    if not text.strip(" .,!?-…") or not res.words:
        return False
    if len(text) >= 24 and compression_ratio(text) > max_compression:
        return False
    if len(res.words) > max(span_s, 1.0) * RECOVER_MAX_WORDS_PER_S:
        return False
    if res.avg_logprob is not None and res.avg_logprob < min_logprob:
        return False
    if (
        res.no_speech_prob is not None
        and res.no_speech_prob > NO_SPEECH_MAX
        and (res.avg_logprob is None or res.avg_logprob < nospeech_logprob)
    ):
        return False
    return True


def lift_level(clip: np.ndarray, target: float, max_gain: float) -> np.ndarray:
    """``clip`` amplified (``AutoGain``: never attenuated) until its loud blocks hit ``target``."""
    from steno.vad import AutoGain

    gain = AutoGain(target, max_gain, history_s=len(clip) / SAMPLE_RATE + 1.0)
    factor = gain.update(clip)
    if factor <= 1.0:
        return clip
    return np.clip(clip * factor, -1.0, 1.0).astype(np.float32)


def _decode_chunks(
    a: float, b: float, timeline: LanguageTimeline | None, chunk_s: float = RECOVER_CHUNK_S
) -> list[tuple[float, float]]:
    """``[a, b]`` cut at language changes of the timeline and into pieces of <= ``chunk_s``."""
    spans = [(x, y) for x, y, _ in timeline.spans(a, b)] if timeline is not None else [(a, b)]
    out: list[tuple[float, float]] = []
    for x, y in spans or [(a, b)]:
        n = max(1, int(np.ceil((y - x) / chunk_s - 1e-9)))
        edges = np.linspace(x, y, n + 1)
        out.extend((float(p), float(q)) for p, q in zip(edges[:-1], edges[1:], strict=True))
    return [(x, y) for x, y in out if y - x >= 0.5]


def recover_lines(
    stretches: dict[str, list[tuple[float, float]]],
    audio_of: Callable[[str], np.ndarray | None],
    transcriber_of: Callable[[], Any],
    origins: dict[str, float],
    timeline: LanguageTimeline | None,
    existing: Sequence[Line],
    live: Sequence[Line],
    cfg: Config,
    progress: Progress | None = None,
) -> tuple[list[Line], RecoveryReport]:
    """Decode the sparse ``stretches`` again from the kept audio; the new lines (not yet
    assigned to speakers) and a report. ``audio_of(stream)`` is None without kept audio.

    Each stretch is lifted to a normal level first (``lift_level``), decoded with the model of
    its language (``[post] asr_model`` / ``english_model``, by the timeline), checked by
    ``accept_recovered`` and cut back to the stretch (words elsewhere already exist). Mic words
    that overlap loopback speech the live pass did not accept are dropped like in the long-form
    echo rule.
    """
    p = cfg.post
    report = RecoveryReport(found=sum(len(v) for v in stretches.values()))
    t_begin = time.perf_counter()
    if not report.found:
        return [], report
    missing = [n for n, v in stretches.items() if v and audio_of(n) is None]
    work = {n: v for n, v in stretches.items() if v and n not in missing}
    if missing:
        report.note = "no kept audio for " + ", ".join(sorted(missing))
    if not work:
        return [], report
    pieces = [(n, c) for n, spans in sorted(work.items()) for a, b in spans
              for c in _decode_chunks(a, b, timeline)]
    transcriber = transcriber_of()
    echo_loop = [(ln.t_start, ln.t_end) for ln in list(existing) + list(live)
                 if ln.source == "loopback"]
    live_mic = [(ln.t_start, ln.t_end) for ln in live if ln.source == "mic"]
    out: list[Line] = []
    touched: set[tuple[str, float, float]] = set()
    for i, (name, (a, b)) in enumerate(pieces):
        _say(progress, "recovering quiet speech", i, len(pieces))
        samples = audio_of(name)
        assert samples is not None
        off = origins.get(name, 0.0)
        c0 = max(0.0, a - off - RECOVER_PAD_S)
        c1 = min(len(samples) / SAMPLE_RATE, b - off + RECOVER_PAD_S)
        clip = samples[int(c0 * SAMPLE_RATE) : int(c1 * SAMPLE_RATE)]
        if len(clip) < 0.5 * SAMPLE_RATE:
            continue
        clip = lift_level(clip, p.recover_target_rms, p.recover_max_gain)
        try:
            res = _transcribe_clip(transcriber, clip, p.asr_beam_size, at=a)
        except Exception:
            log.exception("Re-decoding the quiet stretch %.1f-%.1f s of %s failed", a, b, name)
            continue
        if not accept_recovered(
            res, b - a, max_compression=p.asr_max_compression, min_logprob=p.recover_min_logprob,
            nospeech_logprob=p.asr_min_logprob,
        ):
            continue
        shifted = [Word(w.start + c0 + off, w.end + c0 + off, w.text) for w in res.words]
        ws = clip_words(shifted, a, b)
        if name == "mic" and cfg.echo.enabled and echo_loop:
            ws, _ = drop_echo_words(ws, live_mic, echo_loop)
        if not ws:
            continue
        line = Line(0, name, ws[0].start, ws[-1].end, " ".join(w.text for w in ws),
                    res.lang or DEFAULT_MODE, ws, res.avg_logprob, redone=True)
        out.append(replace(line, seq=nearest_live_seq(line, list(live))))
        report.words += len(ws)
        touched.add((name, round(a, 3), round(b, 3)))
    report.stretches = len(touched)
    report.seconds = time.perf_counter() - t_begin
    return out, report


# --------------------------------------------------------------------------- names


@dataclass(frozen=True)
class LiveName:
    """A live line whose speaker had a name when finalize ran."""

    source: str
    t_start: float
    t_end: float
    name: str
    profile_id: str | None
    locked: bool  # True: set by the user (`steno name`); False: an enrolled-voice match


@dataclass(frozen=True)
class ClusterName:
    speaker_id: str
    name: str
    locked: bool = False


def live_names(session_dir: Path, segments: Sequence[Segment]) -> list[LiveName]:
    """The named speakers of the live transcript (manual cluster names and profile matches)."""
    data = labels.SessionLabels(session_dir).load()
    ids = labels.effective_speaker_ids(session_dir, list(segments))
    # lines the user moved to somebody ("Who is this?") count as named by hand, whoever they were
    moved = {seg.seq: (seg, hit) for seg, _, hit in
             labels.reassigned_lines(session_dir, list(segments))}
    out = []
    for seg in segments:
        if seg.seq in moved:
            shown, hit = moved[seg.seq]
            out.append(LiveName(seg.source, seg.t_start, seg.t_end, shown.speaker,
                                hit.get("profile_id"), True))
            continue
        sid = ids.get(seg.seq, "")
        if sid.startswith(labels.PROFILE_PREFIX):
            pid = sid[len(labels.PROFILE_PREFIX):]
            name = data.get("profiles", {}).get(pid)
            if name:
                out.append(LiveName(seg.source, seg.t_start, seg.t_end, str(name), pid, False))
            continue
        entry = data.get("clusters", {}).get(sid) or {}
        if entry.get("name"):
            pid = entry.get("profile_id")
            out.append(
                LiveName(seg.source, seg.t_start, seg.t_end, str(entry["name"]), pid, True)
            )
    return out


def vote_names(
    turns: Sequence[SpeakerTurn], live: Sequence[LiveName], min_s: float = NAME_MIN_S
) -> dict[int, LiveName]:
    """Which final cluster inherits which live name.

    Every named live line votes, with its overlap in seconds, for the clusters whose
    turns (same stream) cover it. Locked names (the user's own) are settled first, then
    profile matches; within a group the strongest (cluster, name) pair wins and each
    cluster and each name is used once. Pairs under ``min_s`` seconds are ignored.
    """
    votes: dict[tuple[bool, int, str], float] = {}
    meta: dict[str, LiveName] = {}
    by_stream: dict[str, list[SpeakerTurn]] = {}
    for t in turns:
        by_stream.setdefault(t.stream, []).append(t)
    for ln in live:
        meta.setdefault(ln.name, ln)
        for t in by_stream.get(ln.source, []):
            ov = min(ln.t_end, t.t_end) - max(ln.t_start, t.t_start)
            if ov > 0:
                key = (ln.locked, t.cluster, ln.name)
                votes[key] = votes.get(key, 0.0) + ov
    result: dict[int, LiveName] = {}
    used: set[str] = set()
    for locked in (True, False):
        ranked = sorted(
            ((v, c, n) for (lk, c, n), v in votes.items() if lk == locked), reverse=True
        )
        for v, cluster, name in ranked:
            if v < min_s or cluster in result or name in used:
                continue
            first = meta[name]
            result[cluster] = replace(first, locked=locked)
            used.add(name)
    return result


def name_final_clusters(
    diar: DiarizationResult, live: Sequence[LiveName]
) -> list[ClusterName]:
    """Final id and display name of every cluster (see the module docstring, point 4)."""
    voted = vote_names(diar.turns, live)
    first: dict[int, float] = {}
    for t in diar.turns:
        first[t.cluster] = min(first.get(t.cluster, np.inf), t.t_start)
    out: dict[int, ClusterName] = {}
    for c, ln in voted.items():
        if ln.profile_id:
            out[c] = ClusterName(labels.PROFILE_PREFIX + ln.profile_id, ln.name, ln.locked)
    for c, sid in enumerate(diar.speaker_ids):
        if c not in out and c not in voted and sid.startswith(labels.PROFILE_PREFIX):
            out[c] = ClusterName(sid, diar.profile_names.get(sid[2:], sid))
    n = 1
    for c in sorted(range(len(diar.speaker_ids)), key=lambda c: first.get(c, np.inf)):
        if c in out:
            continue
        ln = voted.get(c)
        name = ln.name if ln else f"Speaker {n}"
        out[c] = ClusterName(f"S{n}", name, bool(ln and ln.locked))
        n += 1
    return [out[c] for c in range(len(diar.speaker_ids))]


# --------------------------------------------------------------------------- orchestration


@dataclass
class Deps:
    """Heavy collaborators, replaceable in tests."""

    embedder: Any = None
    segmenter: Any = None
    audio_loader: Callable[[Path], np.ndarray] | None = None
    transcriber_factory: Callable[[], Any] | None = None


@dataclass
class FinalizeResult:
    segments: int
    live_segments: int
    redone: int = 0  # lines transcribed again and replaced
    flagged: int = 0  # lines considered for re-transcription
    speakers: list[tuple[str, str, float]] = field(default_factory=list)  # id, name, seconds
    seconds: float = 0.0
    audio_s: float = 0.0
    llm_fix: dict[str, Any] | None = None
    diar_seconds: float = 0.0
    asr_mode: str = "selective"
    longform: LongformReport | None = None
    diarization: str = "thorough"  # "fast", "thorough" or "none" (no window embeddings)
    revised: int = 0  # refined mode: live lines whose text is a refine revision
    fell_back: bool = False  # refined mode asked for, but the session had no revisions
    diar_source: str = ""  # fast: "incremental" (diar.bin) or "windows" (windows.bin)
    recovery: RecoveryReport | None = None  # None: not attempted (disabled, off mode, no turns)
    repairs: RepairReport | None = None  # None: ``[post] repair_lines`` is off


def load_flac(path: Path) -> np.ndarray:
    try:
        import soundfile
    except ImportError as exc:
        raise FinalizeError("Finalize needs the 'audio' extra (soundfile)") from exc
    data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE:
        raise FinalizeError(f"{path.name}: expected {SAMPLE_RATE} Hz audio, got {rate}")
    return data.mean(axis=1).astype(np.float32)


def diarize_params(cfg: Config) -> DiarizeParams:
    p = cfg.post
    return DiarizeParams(
        step_s=p.seg_step_s, min_clean_s=p.seg_min_clean_s, minor_points=p.minor_points,
        split_cos=p.split_cos if p.split_cos > 0 else None, split_min_s=p.split_min_s,
    )


def _read_meta(session_dir: Path) -> dict[str, Any]:
    import json

    try:
        data = json.loads((session_dir / META_NAME).read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _say(progress: Progress | None, stage: str, done: int = 0, total: int = 0) -> None:
    if progress is not None:
        progress(stage, done, total)


def finalize_session(
    session_dir: Path,
    cfg: Config,
    store: ProfileStore,
    *,
    num_speakers: int | None = None,
    full_asr: bool = False,
    asr_mode: str | None = None,
    thorough: bool | None = None,
    deps: Deps | None = None,
    post_edit: Callable[[list[Segment]], tuple[list[Segment], dict[str, Any]]] | None = None,
    progress: Progress | None = None,
) -> FinalizeResult:
    """Run the whole pass for one session and write ``final.*`` (see the module docstring).

    ``asr_mode`` overrides ``[post] asr_mode``, ``thorough`` (True: pyannote over the kept
    audio, False: the live window embeddings) overrides ``[post] diarization``. ``full_asr``
    only matters in ``selective`` mode (every live line is transcribed again); ``longform``
    transcribes everything anyway.
    """
    t_begin = time.perf_counter()
    mode = asr_mode or cfg.post.asr_mode
    if mode not in ASR_MODES:
        raise FinalizeError(f"unknown ASR mode {mode!r}; use one of: {', '.join(ASR_MODES)}")
    session_dir = Path(session_dir)
    deps = deps or Deps()
    if num_speakers is not None and num_speakers < 1:
        raise FinalizeError("the number of speakers must be at least 1")
    expected = participants.read(session_dir)  # who the meeting said it had (participants.json)
    if num_speakers is None and expected.count:
        num_speakers = expected.count  # an explicit number still wins
    drafts = transcript.read_segments(session_dir)
    if not drafts:
        raise FinalizeError("session has no transcript lines")
    if thorough is None:
        thorough = cfg.post.diarization == "thorough"
    meta = _read_meta(session_dir)
    origins = {k: float(v) for k, v in (meta.get("stream_origins") or {}).items()}
    loader = deps.audio_loader or load_flac
    streams = sorted({s.source for s in drafts} | set(meta.get("sources", [])))
    kept = {n: session_dir / f"audio-{n}.flac" for n in streams
            if (session_dir / f"audio-{n}.flac").is_file()}
    revisions = transcript.read_revisions(session_dir)
    fell_back = False
    if mode == "refined" and not revisions and kept:
        log.info("No refine revisions in this session: using long-form ASR instead")
        mode, fell_back = "longform", True
    live = drafts if mode == "off" else transcript.read_best(session_dir)
    revised = sum(1 for s in live if s.rev is not None)
    audio: dict[str, np.ndarray] = {}
    if thorough or mode in ("longform", "selective"):
        audio = {name: loader(path) for name, path in kept.items()}
        if not audio:
            raise FinalizeError(
                "no kept audio in this session (audio-<stream>.flac); record with --keep-audio, "
                "or use the defaults ([post] asr_mode = \"refined\", diarization = \"fast\")"
            )
    audio_s = (
        max(len(a) for a in audio.values()) / SAMPLE_RATE if audio
        else max(s.t_end for s in live)
    )

    # 1. diarization -------------------------------------------------------------------
    params = diarize_params(cfg)
    matcher = ProfileMatcher(participants.restrict(store.list(), expected),
                             cfg.speakers.accept_threshold, cfg.speakers.margin)
    t_diar = time.perf_counter()
    if thorough:
        embedder, segmenter = deps.embedder, deps.segmenter
        if embedder is None:
            from steno.speakers import create_embedder

            embedder = create_embedder(replace(cfg.speakers, num_threads=cfg.post.threads))
            embedder.load()
        if segmenter is None:
            from steno.segmentation import PyannoteSegmenter

            segmenter = PyannoteSegmenter(num_threads=cfg.post.threads)
            segmenter.load()
        stats: list[StreamStats] = [
            extract_stream(name, a, segmenter, embedder, params,
                           (lambda st, d, n, name=name: _say(progress, f"{st} {name}", d, n)))
            for name, a in audio.items()
        ]
        diar = resolve(stats, params, cfg.speakers, num_speakers=num_speakers, matcher=matcher)
        shifted = [
            replace(t, t_start=t.t_start + origins.get(t.stream, 0.0),
                    t_end=t.t_end + origins.get(t.stream, 0.0))
            for t in diar.turns
        ]
        diar = replace(diar, turns=shifted)
        diarization = "thorough"
        diar_source = "audio"
    else:
        _say(progress, "clustering speakers")
        incremental = _load_incremental(session_dir)
        windows = SessionWindows.load(session_dir)
        if incremental:
            diar = resolve(incremental, params, cfg.speakers, num_speakers=num_speakers,
                           matcher=matcher)
            diar = replace(diar, turns=[
                replace(t, t_start=t.t_start + origins.get(t.stream, 0.0),
                        t_end=t.t_end + origins.get(t.stream, 0.0))
                for t in diar.turns
            ])
            diarization, diar_source = "fast", "incremental"
        elif windows is not None and len(windows):
            diar = diarize_windows(
                windows.stream, windows.t0, windows.t1, windows.emb, cfg.speakers, params,
                num_speakers=num_speakers, matcher=matcher,
            )
            diarization, diar_source = "fast", "windows"
        else:
            log.warning("No window embeddings in this session: the live speaker labels are kept")
            diar = DiarizationResult([], [], {}, np.zeros((0, 0), dtype=np.float32), 0)
            diarization, diar_source = "none", ""
    diar_seconds = time.perf_counter() - t_diar
    names = name_final_clusters(diar, live_names(session_dir, live))

    # 2. ASR ---------------------------------------------------------------------------
    lines = [Line.from_segment(s) for s in live]
    flagged = [
        i for i, ln in enumerate(lines)
        if mode == "selective" and ln.source in audio and (ln.t_end - ln.t_start) >= MIN_REASR_S
        and (full_asr or is_low_confidence(ln, cfg.post.asr_min_logprob,
                                           cfg.post.asr_max_compression))
    ]
    redone = 0
    report: LongformReport | None = None
    transcriber: Any = None  # built when the first pass needs it; recovery reuses it
    timeline = LanguageTimeline.from_meta(meta, default=mode_of(cfg.asr.language) or DEFAULT_MODE)
    if mode == "longform":
        transcriber = (deps.transcriber_factory
                       or _default_transcriber(cfg, timeline, meta, longform=True))()
        _load(transcriber, cfg.post.asr_model)
        lines, report = longform_lines(
            audio, origins, lines, transcriber,
            batch_size=cfg.post.longform_batch_size, beam_size=cfg.post.longform_beam_size,
            max_compression=cfg.post.asr_max_compression, echo_enabled=cfg.echo.enabled,
            detect_english=cfg.refine.detect_english, progress=progress,
        )
        redone = report.lines
    elif flagged:
        transcriber = (deps.transcriber_factory or _default_transcriber(cfg, timeline, meta))()
        _load(transcriber, cfg.post.asr_model)
        for n, i in enumerate(flagged):
            _say(progress, "transcribing", n, len(flagged))
            ln = lines[i]
            off = origins.get(ln.source, 0.0)
            a0 = max(0.0, ln.t_start - off - REASR_PAD_S)
            a1 = ln.t_end - off + REASR_PAD_S
            clip = audio[ln.source][int(a0 * SAMPLE_RATE) : int(a1 * SAMPLE_RATE)]
            try:
                res = _transcribe_clip(transcriber, clip, cfg.post.asr_beam_size,
                                       at=ln.t_start)
            except Exception:
                log.exception("Re-transcription failed for line %d", ln.seq)
                continue
            start = a0 + off
            words = clip_words(
                [Word(start + w.start, start + w.end, w.text) for w in res.words],
                ln.t_start - REASR_PAD_S, ln.t_end + REASR_PAD_S,
            )
            res = replace(res, words=words, text=" ".join(w.text for w in words))
            if accept_reasr(ln, res, full=full_asr, min_logprob=cfg.post.asr_min_logprob,
                            max_compression=cfg.post.asr_max_compression):
                lines[i] = replace(ln, text=res.text, words=words, avg_logprob=res.avg_logprob,
                                   lang=res.lang or ln.lang, redone=True)
                redone += 1

    by_stream: dict[str, list[tuple[float, float, str]]] = {}
    for t in diar.turns:
        by_stream.setdefault(t.stream, []).append((t.t_start, t.t_end, names[t.cluster].speaker_id))

    # 2b. quiet speech the ASR missed ------------------------------------------------------
    recovery: RecoveryReport | None = None
    if cfg.post.recover and by_stream and mode != "off":
        sparse = {
            name: find_sparse_stretches(
                turns, [w for ln in lines if ln.source == name for w in line_words(ln)],
                cfg.post.recover_min_speech_s, cfg.post.recover_min_words_per_s)
            for name, turns in by_stream.items()
        }

        def audio_of(name: str) -> np.ndarray | None:
            if name not in audio and name in kept:
                audio[name] = loader(kept[name])
            return audio.get(name)

        def transcriber_of() -> Any:
            nonlocal transcriber
            if transcriber is None:
                transcriber = (deps.transcriber_factory
                               or _default_transcriber(cfg, timeline, meta))()
                _load(transcriber, cfg.post.asr_model)
            return transcriber

        new_lines, recovery = recover_lines(
            sparse, lambda n: audio_of(n) if n in kept else None, transcriber_of, origins,
            timeline, lines, [Line.from_segment(s) for s in live], cfg, progress)
        lines = sorted(lines + new_lines, key=lambda ln: (ln.t_start, ln.t_end))

    # 3. words -> speakers ---------------------------------------------------------------
    final_lines = merge_lines(build_final_lines(lines, by_stream), cfg.post.merge_gap_s)
    repairs: RepairReport | None = None
    if cfg.post.repair_lines:  # speaker changes a word or two off; the user's corrections stay
        final_lines, repairs = repair_lines(final_lines, protected_spans(session_dir))

    # 4. write ---------------------------------------------------------------------------
    started = _started_at(meta, session_dir)
    display = {n.speaker_id: n.name for n in names}
    live_name = {s.seq: s.speaker for s in labels.resolve_segments(session_dir, live)}
    out: list[Segment] = []
    for seq, fl in enumerate(final_lines, start=1):
        sid = fl.speaker_id
        if sid.startswith("live:"):  # no final turn explained these words: keep the live label
            speaker = live_name.get(int(sid[5:]), labels.UNKNOWN_NAME)
            sid = labels.UNKNOWN_ID
        else:
            speaker = display.get(sid, labels.UNKNOWN_NAME)
        out.append(
            Segment(
                seq=seq,
                t_start=round(fl.t_start, 2),
                t_end=round(fl.t_end, 2),
                wall=(started + timedelta(seconds=fl.t_start)).isoformat(timespec="seconds"),
                source=fl.source,
                speaker=speaker,
                text=fl.text,
                lang=fl.lang,
                speaker_id=sid,
                avg_logprob=None if fl.avg_logprob is None else round(fl.avg_logprob, 3),
                words=[[round(w.start, 2), round(w.end, 2), w.text] for w in fl.words] or None,
                final=True,
            )
        )
    fix_report = None
    if post_edit is not None and out:
        _say(progress, "llm-fix")
        out, fix_report = post_edit(out)

    seconds_by_id: dict[str, float] = {}
    for s in out:
        seconds_by_id[s.speaker_id or ""] = seconds_by_id.get(s.speaker_id or "", 0.0) + (
            s.t_end - s.t_start)
    unique = {c.speaker_id: c for c in names}  # clusters sharing one person count once
    speakers = [(c.speaker_id, c.name, seconds_by_id.get(c.speaker_id, 0.0))
                for c in unique.values()]
    speakers = [t for t in speakers if t[2] > 0]
    if not names:  # no diarization at all: the live labels are all there is
        by_name: dict[str, float] = {}
        for s in out:
            by_name[s.speaker] = by_name.get(s.speaker, 0.0) + (s.t_end - s.t_start)
        speakers = [(labels.UNKNOWN_ID, name, secs) for name, secs in by_name.items()]
    result = FinalizeResult(
        len(out), len(live), redone, len(flagged), sorted(speakers, key=lambda t: -t[2]),
        time.perf_counter() - t_begin, audio_s, fix_report, diar_seconds, mode, report,
        diarization, revised, fell_back, diar_source, recovery, repairs,
    )
    _write_outputs(session_dir, out, names, result, cfg, num_speakers, full_asr)
    if (session_dir / labels.REASSIGN_NAME).is_file():  # final.md shows the user's corrections
        write_final_markdown(session_dir)
    return result


def _load_incremental(session_dir: Path) -> list[StreamStats] | None:
    """``diar.bin`` of a session recorded with ``[refine] diarize`` (None: absent or unreadable)."""
    from steno import livediar

    try:
        return livediar.load_stats(session_dir)
    except Exception:
        log.exception("Could not read %s; clustering the window embeddings instead",
                      livediar.DIAR_NAME)
        return None


def _default_transcriber(cfg: Config, timeline: LanguageTimeline, meta: dict[str, Any], *,
                         longform: bool = False):
    """The re-transcription backend: ``[post] asr_model`` / ``english_model`` by the meeting's
    language timeline (a session of a legacy single language, ``session.json`` ``language`` not
    a mode, keeps the one ``[post] asr_model`` with that language)."""

    def make():
        from steno.asr import create_transcriber
        from steno.language import create_router

        beam = cfg.post.longform_beam_size if longform else cfg.post.asr_beam_size
        legacy = meta.get("language")
        if isinstance(legacy, str) and legacy and mode_of(legacy) is None:
            return create_transcriber(
                replace(cfg.asr, model=cfg.post.asr_model, language=legacy, beam_size=beam))
        return create_router(cfg.asr, timeline, sv_model=cfg.post.asr_model,
                             en_model=cfg.post.english_model, beam_size=beam)

    return make


def _load(transcriber, model: str) -> None:
    try:
        transcriber.load()
    except Exception as exc:
        log.exception("Could not load ASR model %s", model)
        raise FinalizeError(
            f"could not load the ASR model {model!r} ({type(exc).__name__}: {exc}); "
            "check [post] asr_model, or use `--asr-mode off`"
        ) from exc


def _transcribe_clip(transcriber, clip: np.ndarray, beam_size: int,
                     at: float | None = None) -> AsrResult:
    route = {"at": at} if getattr(transcriber, "routes_language", False) else {}
    detailed = getattr(transcriber, "transcribe_detailed", None)
    if detailed is not None:
        return detailed(clip, beam_size=beam_size, **route)
    text, lang, words = transcriber.transcribe_words(clip, **route)
    return AsrResult(text, lang, list(words))


def _started_at(meta: dict[str, Any], session_dir: Path) -> datetime:
    try:
        return datetime.fromisoformat(str(meta["started_at"]))
    except (KeyError, ValueError):
        try:
            return datetime.strptime(session_dir.name, transcript.SESSION_ID_FORMAT)
        except ValueError:
            return datetime.now().replace(microsecond=0)


def _write_outputs(
    session_dir: Path,
    segments: list[Segment],
    names: list[ClusterName],
    result: FinalizeResult,
    cfg: Config,
    num_speakers: int | None,
    full_asr: bool,
) -> None:
    import json

    atomic_write_text(session_dir / FINAL_NAME, "".join(s.to_json() + "\n" for s in segments))
    atomic_write_text(
        session_dir / FINAL_MARKDOWN_NAME, "".join(format_line(s) + "\n\n" for s in segments)
    )
    meta = {
        "v": 1,
        "created": now_iso(),
        "steno_version": __version__,
        "segments": len(segments),
        "live_segments": result.live_segments,
        "speakers": [
            {"id": sid, "name": name, "seconds": round(sec, 1),
             "locked": any(n.speaker_id == sid and n.locked for n in names)}
            for sid, name, sec in result.speakers
        ],
        "diarization": (
            "pyannote-segmentation-3.0 + CAM++ + spectral clustering"
            if result.diarization == "thorough"
            else "live pyannote windows + CAM++ (diar.bin) + spectral clustering (fast)"
            if result.diarization == "fast" and result.diar_source == "incremental"
            else "live window embeddings + spectral clustering (fast)"
            if result.diarization == "fast"
            else "none (live speaker labels)"
        ),
        "diarization_mode": result.diarization,
        "diarization_source": result.diar_source or None,
        "revised_lines": result.revised if result.asr_mode == "refined" else None,
        "asr_fell_back_to_longform": result.fell_back,
        "asr_mode": result.asr_mode,
        "asr_model": (
            None if result.asr_mode in ("off", "refined") else cfg.post.asr_model
        ),
        "asr_redone": result.redone,
        "asr_flagged": result.flagged,
        "full_asr": full_asr and result.asr_mode == "selective",
        "longform": None if result.longform is None else {
            "lines": result.longform.lines,
            "words": result.longform.words,
            "echo_words_dropped": result.longform.echo_dropped,
            "streams_kept_live": result.longform.fallback,
            "seconds": round(result.longform.seconds, 1),
        },
        "recovered_stretches": None if result.recovery is None else result.recovery.stretches,
        "recovered_words": None if result.recovery is None else result.recovery.words,
        "recovery_note": None if result.recovery is None else result.recovery.note,
        "line_repairs": None if result.repairs is None else {
            "snapped": result.repairs.snapped, "merged": result.repairs.merged,
            "seams": result.repairs.seams},
        "num_speakers": num_speakers,
        "llm_fix": result.llm_fix,
        "seconds": round(result.seconds, 1),
        "audio_seconds": round(result.audio_s, 1),
    }
    atomic_write_text(session_dir / FINAL_META_NAME, json.dumps(meta, indent=2) + "\n")


def has_final(session_dir: Path) -> bool:
    return (Path(session_dir) / FINAL_NAME).is_file()


def read_final(session_dir: Path) -> list[Segment]:
    """``final.jsonl`` exactly as finalize wrote it (its own speaker ids, no corrections)."""
    return transcript.read_segments(session_dir, name=FINAL_NAME)


def read_final_resolved(session_dir: Path) -> list[Segment]:
    """``final.jsonl`` with the user's corrections ("Who is this?", ``reassign.json``) applied:
    what the app, the summary and the exports show."""
    return labels.resolve_final(session_dir, read_final(session_dir))


def write_final_markdown(session_dir: Path) -> None:
    """Rewrite ``final.md`` with the corrected names."""
    atomic_write_text(
        Path(session_dir) / FINAL_MARKDOWN_NAME,
        "".join(format_line(s) + "\n\n" for s in read_final_resolved(session_dir)))
