"""Meeting language: which speech model hears which part of a meeting.

A meeting has one of three language modes, chosen in the dock before recording and
changeable while recording:

- ``sv`` (default): KB-whisper (Swedish fine-tune) with the Swedish initial prompt. It
  handles English words inside Swedish sentences; refine and finalize additionally check
  every 30 s chunk for a longer English stretch (``[refine] detect_english``).
- ``en``: a multilingual Whisper model (``english_model`` of ``[asr]`` / ``[refine]`` /
  ``[post]``) with ``language="en"`` and no Swedish prompt, for live, refine and finalize.
- ``auto``: whole stretches change language. Live: the utterance is detected as Swedish or
  English with the multilingual model (its language identification is far more reliable than
  that of a Swedish fine-tune, and only these two languages are chosen between) and decoded
  by the matching model; very short utterances keep the language of the previous one.
  Refine and finalize: every 30 s chunk is detected and the chunks of one language that
  follow each other are decoded together by that language's model.

``LanguageTimeline`` records the mode a meeting started with and every change with its time
(session clock, seconds). ``LanguageRouter`` is a transcriber that holds one model per
language, loads the second one lazily (on the first switch to a mode that needs it) and
decodes every time range with the model of the mode that was active then. The engine, the
refine worker and ``finalize`` all go through it, so a stretch is decoded in the language
it was recorded in.
"""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from steno.asr import (
    SAMPLE_RATE,
    AsrConfig,
    AsrResult,
    LongSegment,
    create_transcriber,
    pick_sv_en,
)
from steno.windows import Word

log = logging.getLogger(__name__)

MODES = ("sv", "en", "auto")
DEFAULT_MODE = "sv"
LABELS = {"sv": "Svenska", "en": "English", "auto": "Auto"}

LANG_WINDOW_S = 30.0  # refine / finalize: language is decided per chunk this long (auto)
MIN_DETECT_S = 1.5  # live: shorter utterances keep the language of the previous one
QUIET_RMS = 0.002  # a chunk this quiet carries no language: it joins its neighbour
MIN_CLIP_S = 0.3  # shorter ranges are not worth a decoding pass

#: The models a mode needs (``auto`` needs both: the English one also detects the language).
NEEDS = {"sv": ("sv",), "en": ("en",), "auto": ("sv", "en")}


def mode_of(value: object) -> str | None:
    """``value`` when it is a language mode, else None (e.g. a legacy two-letter code)."""
    return value if isinstance(value, str) and value in MODES else None


def check_mode(value: object) -> str:
    """``value`` as a mode; ``ValueError`` (shown to the user) for anything else."""
    mode = mode_of(value)
    if mode is None:
        raise ValueError(f"language must be one of: {', '.join(MODES)}")
    return mode


# --------------------------------------------------------------------------- timeline


@dataclass
class LanguageTimeline:
    """The language mode of a meeting over time: ``initial`` from time 0, then ``changes``."""

    initial: str = DEFAULT_MODE
    changes: list[tuple[float, str]] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def current(self) -> str:
        with self._lock:
            return self.changes[-1][1] if self.changes else self.initial

    def mode_at(self, t: float) -> str:
        """The mode in force at session time ``t``."""
        with self._lock:
            mode = self.initial
            for at, m in self.changes:
                if at > t:
                    break
                mode = m
            return mode

    def add(self, t: float, mode: str) -> bool:
        """Switch to ``mode`` at session time ``t``; False (nothing recorded) if it is the
        current mode already. A change never lies before the previous one."""
        mode = check_mode(mode)
        with self._lock:
            last_t, last = self.changes[-1] if self.changes else (0.0, self.initial)
            if mode == last:
                return False
            self.changes.append((round(max(t, last_t), 3), mode))
            return True

    def spans(self, t0: float, t1: float) -> list[tuple[float, float, str]]:
        """``[t0, t1]`` cut at the changes: ``(start, end, mode)`` pieces, in order."""
        if t1 <= t0:
            return []
        with self._lock:
            marks = [(0.0, self.initial), *self.changes]
        out: list[tuple[float, float, str]] = []
        for i, (at, mode) in enumerate(marks):
            end = marks[i + 1][0] if i + 1 < len(marks) else float("inf")
            a, b = max(at, t0), min(end, t1)
            if b > a:
                out.append((a, b, mode))
        return out

    def as_meta(self) -> dict[str, Any]:
        """The fields stored in ``session.json``."""
        with self._lock:
            return {
                "language": self.initial,
                "language_changes": [{"t": t, "language": m} for t, m in self.changes],
            }

    @classmethod
    def from_meta(cls, meta: dict[str, Any], default: str = DEFAULT_MODE) -> LanguageTimeline:
        """Read ``session.json``; a missing or unknown value means ``default``."""
        initial = mode_of(meta.get("language")) or default
        timeline = cls(initial)
        raw = meta.get("language_changes")
        for item in raw if isinstance(raw, list) else []:
            try:
                t, mode = float(item["t"]), mode_of(item["language"])
            except (KeyError, TypeError, ValueError):
                continue
            if mode is not None:
                timeline.add(t, mode)
        return timeline


# --------------------------------------------------------------------------- router


def _shift(seg: LongSegment, offset: float) -> LongSegment:
    return LongSegment(
        seg.start + offset, seg.end + offset, seg.text,
        [Word(w.start + offset, w.end + offset, w.text) for w in seg.words], seg.avg_logprob,
    )


class LanguageRouter:
    """A transcriber with one model per language, chosen by the meeting's language timeline.

    ``sv`` and ``en`` build the transcribers (nothing is loaded by building them). Models
    are loaded on first use; ``prepare(mode)`` loads the ones a mode needs ahead of time and
    ``loading`` tells whether that is going on. The ``en`` transcriber must offer
    ``detect_language(audio) -> {code: probability}`` for the ``auto`` mode.
    """

    routes_language = True  # callers may pass ``at=`` / ``start_s=`` (session time)

    def __init__(
        self,
        timeline: LanguageTimeline,
        sv: Callable[[], Any],
        en: Callable[[], Any],
    ):
        self.timeline = timeline
        self._factories = {"sv": sv, "en": en}
        self._models: dict[str, Any] = {}
        self._loaded: set[str] = set()
        self._locks = {"sv": threading.Lock(), "en": threading.Lock()}
        self._state = threading.Lock()
        self._loading = 0
        self._last = DEFAULT_MODE  # language of the previous live utterance (auto)

    # -- models --------------------------------------------------------------------

    def _instance(self, lang: str):
        with self._state:
            if lang not in self._models:
                self._models[lang] = self._factories[lang]()
            return self._models[lang]

    def _get(self, lang: str):
        """The loaded model of ``lang`` (loaded now if it is not yet)."""
        tr = self._instance(lang)
        if lang in self._loaded:
            return tr
        with self._locks[lang]:  # another thread may be loading it: wait, then reuse
            if lang not in self._loaded:
                with self._state:
                    self._loading += 1
                try:
                    log.info("Loading the %s speech model %s", lang, getattr(tr, "name", "?"))
                    tr.load()
                    self._loaded.add(lang)
                finally:
                    with self._state:
                        self._loading -= 1
        return tr

    def load(self) -> None:
        """Load what the current mode needs (the engine calls this before capture starts)."""
        self.prepare(self.timeline.current)

    def prepare(self, mode: str) -> None:
        for lang in NEEDS[check_mode(mode)]:
            self._get(lang)

    @property
    def loading(self) -> bool:
        """True while a model is being loaded (a switch to a mode whose model is not there)."""
        with self._state:
            return self._loading > 0

    @property
    def name(self) -> str:
        names = [str(getattr(self._instance(lang), "name", lang))
                 for lang in NEEDS[self.timeline.current]]
        return " + ".join(names)

    # -- which language -------------------------------------------------------------

    def detect(self, audio: np.ndarray) -> str:
        """``sv`` or ``en`` for ``audio`` (its first 30 s), by the multilingual model."""
        probs = self._get("en").detect_language(audio)
        return pick_sv_en(probs)[0]

    def _lang_for(self, audio: np.ndarray, at: float | None) -> str:
        mode = self.timeline.current if at is None else self.timeline.mode_at(at)
        if mode != "auto":
            self._last = mode
            return mode
        if len(audio) < MIN_DETECT_S * SAMPLE_RATE:
            return self._last
        self._last = self.detect(audio)
        return self._last

    # -- live (one utterance) ---------------------------------------------------------

    def transcribe_detailed(
        self, audio: np.ndarray, beam_size: int | None = None, at: float | None = None
    ) -> AsrResult:
        tr = self._get(self._lang_for(audio, at))
        detailed = getattr(tr, "transcribe_detailed", None)
        if detailed is not None:
            return detailed(audio) if beam_size is None else detailed(audio, beam_size=beam_size)
        words_fn = getattr(tr, "transcribe_words", None)
        if words_fn is not None:
            text, lang, words = words_fn(audio)
            return AsrResult(text, lang, list(words or []))
        text, lang = tr.transcribe(audio)
        return AsrResult(text, lang, [])

    def transcribe_words(self, audio: np.ndarray, at: float | None = None):
        res = self.transcribe_detailed(audio, at=at)
        return res.text, res.lang, res.words

    def transcribe(self, audio: np.ndarray, at: float | None = None) -> tuple[str, str]:
        tr = self._get(self._lang_for(audio, at))
        return tr.transcribe(audio)

    # -- long audio (refine window, finalize stream) --------------------------------------

    def language_ranges(
        self, audio: np.ndarray, start_s: float = 0.0
    ) -> list[tuple[float, float, str]]:
        """``(start, end, lang)`` pieces of ``audio`` (which starts at session time
        ``start_s``), one language each: the timeline's modes, with ``auto`` stretches cut
        into 30 s chunks whose language is detected and merged where it stays the same."""
        total = len(audio) / SAMPLE_RATE
        pieces: list[tuple[float, float, str]] = []
        for a, b, mode in self.timeline.spans(start_s, start_s + total):
            if mode != "auto":
                pieces.append((a, b, mode))
                continue
            chunks: list[tuple[float, float, str | None]] = []
            step = LANG_WINDOW_S
            t = a
            while t < b - 1e-6:
                u = min(t + step, b)
                clip = audio[int((t - start_s) * SAMPLE_RATE): int((u - start_s) * SAMPLE_RATE)]
                quiet = (len(clip) < SAMPLE_RATE
                         or float(np.sqrt(np.mean(np.square(clip, dtype=np.float64)))) < QUIET_RMS)
                chunks.append((t, u, None if quiet else self.detect(clip)))
                t = u
            known = [c[2] for c in chunks if c[2]]
            fill = known[0] if known else self._last
            for t, u, lang in chunks:  # a quiet chunk joins the language before it
                fill = lang or fill
                if pieces and pieces[-1][2] == fill and pieces[-1][1] == t:
                    pieces[-1] = (pieces[-1][0], u, fill)
                else:
                    pieces.append((t, u, fill))
        return pieces

    def transcribe_longform(
        self,
        audio: np.ndarray,
        *,
        batch_size: int = 4,
        beam_size: int | None = None,
        progress: Callable[[float, float], None] | None = None,
        detect_english: bool = False,
        start_s: float = 0.0,
    ) -> tuple[list[LongSegment], str]:
        """Like ``WhisperTranscriber.transcribe_longform``; each time range of the audio
        (which starts at session time ``start_s``) is decoded by the model of its language.
        Segment times stay relative to the start of ``audio``."""
        total = len(audio) / SAMPLE_RATE
        out: list[LongSegment] = []
        seconds: dict[str, float] = defaultdict(float)
        for a, b, lang in self.language_ranges(audio, start_s):
            lo, hi = a - start_s, b - start_s
            clip = audio[int(lo * SAMPLE_RATE): int(hi * SAMPLE_RATE)]
            if len(clip) < MIN_CLIP_S * SAMPLE_RATE:
                continue
            tr = self._get(lang)

            def tick(done: float, _total: float, lo: float = lo) -> None:
                if progress is not None:
                    progress(min(lo + done, total), total)

            segs, _ = tr.transcribe_longform(
                clip, batch_size=batch_size, beam_size=beam_size, progress=tick,
                detect_english=detect_english and lang == "sv",
            )
            out.extend(_shift(s, lo) for s in segs)
            seconds[lang] += b - a
        if progress is not None:
            progress(total, total)
        lang = max(seconds, key=lambda k: seconds[k]) if seconds else self.timeline.current
        return out, lang if lang != "auto" else DEFAULT_MODE


def create_router(
    asr: AsrConfig,
    timeline: LanguageTimeline,
    *,
    sv_model: str,
    en_model: str,
    threads: int | None = None,
    beam_size: int | None = None,
) -> LanguageRouter:
    """A router over the two real models: ``sv_model`` as in ``[asr]`` (Swedish prompt) and
    ``en_model`` with language ``en`` and no prompt. Nothing is loaded here."""
    common: dict[str, Any] = {}
    if threads is not None:
        common["cpu_threads"] = threads
    if beam_size is not None:
        common["beam_size"] = beam_size
    sv_cfg = replace(asr, model=sv_model, language="sv", **common)
    en_cfg = replace(asr, model=en_model, language="en", initial_prompt="", **common)
    return LanguageRouter(
        timeline, lambda: create_transcriber(sv_cfg), lambda: create_transcriber(en_cfg)
    )


def create_live(asr: AsrConfig) -> tuple[Any, LanguageTimeline | None]:
    """The live transcriber for ``[asr] language`` and the timeline it shares with the engine
    (and the refine models): a router for a language mode, the plain single-language
    transcriber (and no timeline) for a legacy two-letter code."""
    mode = mode_of(asr.language)
    if mode is None:
        return create_transcriber(asr), None
    timeline = LanguageTimeline(mode)
    router = create_router(asr, timeline, sv_model=asr.model, en_model=asr.english_model)
    return router, timeline
