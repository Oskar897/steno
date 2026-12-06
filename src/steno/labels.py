"""The mutable label layer on top of the append-only transcript.

The JSONL file never changes after a segment is written. Who a segment belongs to
can still change, through two small JSON files in the session directory (no
biometric data, plain text):

``speakers.json``  cluster/profile id -> display name
    {"v": 1,
     "clusters": {"S1": {"name": "Alice", "profile_id": "1a2b3c4d"}, "S2": {}},
     "merged":   {"S3": "S1", "S2": "P:1a2b3c4d"},  # clusters merged into another / a person
     "profiles": {"1a2b3c4d": "Alice"}}           # names of recognised/enrolled people

``labels.json``    refine overlay, seq -> speaker id (preferred over the live label)
    {"v": 1, "created": "...", "segments": {"1": {"speaker_id": "S1", "name": "Speaker 1",
                                                  "conf": 0.71}}}

``participants.json`` ``sources``: a stream that holds only one person (``steno.participants``):
    every line of it is that person, after the labels above and before the corrections below

``reassign.json``  the user's corrections ("Who is this?"), applied after everything above
    {"v": 1, "rules": [
        {"speaker": "P:1a2b3c4d", "from": 83.2, "to": {"name": "Dana"}},
        {"source": "mic", "t_start": 12.3, "t_end": 15.0, "ns": "live",
         "to": {"name": "Alice", "profile_id": "5e6f7a8b"}}]}

Speaker ids: ``S<n>`` session cluster, ``P:<profile id>`` an enrolled person,
``U`` unknown, ``G:<name>`` somebody the user named by hand without a voice profile (only the
reassign layer makes these). ``resolve_segments`` turns the ids into the current display name.
"""

from __future__ import annotations

import json
import re
import threading
from bisect import bisect_left, bisect_right
from dataclasses import replace
from pathlib import Path
from typing import Any

from steno.transcript import (
    MARKDOWN_NAME,
    Segment,
    atomic_write_text,
    format_line,
    read_best,
)

SPEAKERS_NAME = "speakers.json"
OVERLAY_NAME = "labels.json"
UNKNOWN_ID = "U"
UNKNOWN_NAME = "Unknown"
PROFILE_PREFIX = "P:"
GUEST_PREFIX = "G:"
REASSIGN_NAME = "reassign.json"
MAX_RULES = 20000
_EDGE_S = 0.05  # slack when comparing a rule's time with a line's
_PROFILE_ID_RE = re.compile(r"^[0-9a-f]{8}$")
_reassign_lock = threading.Lock()

_CLUSTER_RE = re.compile(r"^[SR](\d+)$")
_SPEC_RE = re.compile(r"^\s*(?:speaker\s*|s)?(\d+)\s*$", re.IGNORECASE)


def cluster_number(speaker_id: str) -> int | None:
    m = _CLUSTER_RE.match(speaker_id)
    return int(m.group(1)) if m else None


def parse_cluster_spec(spec: str) -> str | None:
    """``"S2"``, ``"s2"``, ``"Speaker 2"`` or ``"2"`` -> ``"S2"``; None if not a cluster."""
    m = _SPEC_RE.match(spec)
    return f"S{int(m.group(1))}" if m else None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- speakers.json


class SessionLabels:
    """Read-modify-write access to ``speakers.json``.

    Every mutation re-reads the file first, so a ``steno name`` run while the engine
    is recording does not get overwritten by the engine's next update.
    """

    def __init__(self, session_dir: Path):
        self.path = Path(session_dir) / SPEAKERS_NAME

    # -- raw ---------------------------------------------------------------------

    def load(self) -> dict[str, Any]:
        data = _read_json(self.path)
        data.setdefault("v", 1)
        for key in ("clusters", "merged", "profiles"):
            if not isinstance(data.get(key), dict):
                data[key] = {}
        return data

    def _update(self, mutate) -> None:
        data = self.load()
        mutate(data)
        _write_json(self.path, data)

    def init(self) -> None:
        if not self.path.exists():
            _write_json(self.path, self.load())

    # -- mutations ---------------------------------------------------------------

    def ensure_cluster(self, cluster_id: str) -> None:
        def mutate(data: dict[str, Any]) -> None:
            data["clusters"].setdefault(cluster_id, {})

        if cluster_id not in self.load()["clusters"]:
            self._update(mutate)

    def merge(self, dead: str, survivor: str) -> None:
        """Record that ``dead`` now means ``survivor``; a name carries over if needed."""

        def mutate(data: dict[str, Any]) -> None:
            clusters = data["clusters"]
            gone = clusters.pop(dead, {})
            if survivor in data["merged"]:  # survivor already means a profile (bound cluster)
                data["merged"][dead] = survivor
                return
            keep = clusters.setdefault(survivor, {})
            if gone.get("name") and not keep.get("name"):
                keep.update({k: v for k, v in gone.items() if k in ("name", "profile_id")})
            data["merged"][dead] = survivor

        self._update(mutate)

    def bind_profile(self, cluster_id: str, profile_id: str, name: str) -> bool:
        """Record that a live cluster is the enrolled person ``profile_id``.

        Earlier lines of the cluster then resolve to ``P:<profile_id>`` through the merge
        map (the JSONL is not rewritten). Returns False, changing nothing, when the
        cluster was already named for somebody else by hand (``steno name``).
        """
        target = PROFILE_PREFIX + profile_id
        done = True

        def mutate(data: dict[str, Any]) -> None:
            nonlocal done
            entry = data["clusters"].get(cluster_id) or {}
            if entry.get("name") and entry.get("profile_id") != profile_id:
                done = False
                return
            data["clusters"].pop(cluster_id, None)
            data["merged"][cluster_id] = target
            data["profiles"][profile_id] = name

        self._update(mutate)
        return done

    def set_cluster_name(self, cluster_id: str, name: str, profile_id: str | None) -> None:
        def mutate(data: dict[str, Any]) -> None:
            entry = data["clusters"].setdefault(cluster_id, {})
            entry["name"] = name
            if profile_id:
                entry["profile_id"] = profile_id
                data["profiles"][profile_id] = name

        self._update(mutate)

    def set_profile_name(self, profile_id: str, name: str) -> None:
        def mutate(data: dict[str, Any]) -> None:
            data["profiles"][profile_id] = name

        if self.load()["profiles"].get(profile_id) != name:
            self._update(mutate)

    def rename_profile(self, profile_id: str, name: str) -> bool:
        """Update a person's name everywhere in this session. False if they do not occur."""
        data = self.load()
        clusters = [c for c in data["clusters"].values() if c.get("profile_id") == profile_id]
        if profile_id not in data["profiles"] and not clusters:
            return False
        data["profiles"][profile_id] = name
        for cluster in clusters:
            cluster["name"] = name
        _write_json(self.path, data)
        return True

    def replace_clusters(self, cluster_ids: list[str], profiles: dict[str, str]) -> None:
        """Used by refine: new cluster namespace, old merge map dropped."""

        def mutate(data: dict[str, Any]) -> None:
            data["clusters"] = {cid: {} for cid in cluster_ids}
            data["merged"] = {}
            data["profiles"].update(profiles)

        self._update(mutate)

    # -- resolution --------------------------------------------------------------

    @staticmethod
    def root(data: dict[str, Any], speaker_id: str) -> str:
        merged = data.get("merged", {})
        seen = set()
        while speaker_id in merged and speaker_id not in seen:
            seen.add(speaker_id)
            speaker_id = merged[speaker_id]
        return speaker_id

    def resolve_root(self, speaker_id: str) -> str:
        return self.root(self.load(), speaker_id)

    @classmethod
    def display(cls, data: dict[str, Any], speaker_id: str, fallback: str = "") -> str:
        sid = cls.root(data, speaker_id)
        if sid == UNKNOWN_ID:
            return UNKNOWN_NAME
        if sid.startswith(PROFILE_PREFIX):
            return data.get("profiles", {}).get(sid[len(PROFILE_PREFIX):]) or fallback or sid
        entry = data.get("clusters", {}).get(sid) or {}
        if entry.get("name"):
            return str(entry["name"])
        n = cluster_number(sid)
        return f"Speaker {n}" if n is not None else (fallback or sid)

    def display_name(self, speaker_id: str, fallback: str = "") -> str:
        return self.display(self.load(), speaker_id, fallback)


# --------------------------------------------------------------------------- overlay


def read_overlay(session_dir: Path) -> dict[int, dict[str, Any]]:
    raw = _read_json(Path(session_dir) / OVERLAY_NAME).get("segments", {})
    out: dict[int, dict[str, Any]] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            try:
                if isinstance(value, dict) and value.get("speaker_id"):
                    out[int(key)] = value
            except ValueError:
                continue
    return out


def write_overlay(session_dir: Path, entries: dict[int, dict[str, Any]], created: str) -> None:
    data = {
        "v": 1,
        "created": created,
        "segments": {str(seq): entries[seq] for seq in sorted(entries)},
    }
    _write_json(Path(session_dir) / OVERLAY_NAME, data)


# --------------------------------------------------------------------------- reassign layer


class ReassignError(ValueError):
    """A correction that cannot be stored."""


def target_id(to: dict[str, Any]) -> str:
    """Speaker id of a reassign target: the person's ``P:<id>``, else ``G:<name>`` (case-folded)."""
    pid = to.get("profile_id")
    if pid:
        return PROFILE_PREFIX + str(pid)
    return GUEST_PREFIX + " ".join(str(to.get("name", "")).split()).casefold()


def _target_name(data: dict[str, Any], to: dict[str, Any]) -> str:
    pid = to.get("profile_id")
    if pid:
        return str(data.get("profiles", {}).get(pid) or to.get("name") or PROFILE_PREFIX + pid)
    return str(to.get("name", ""))


def _clean_target(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    name = " ".join(str(raw.get("name", "")).split())
    if not name:
        return None
    to: dict[str, Any] = {"name": name}
    pid = raw.get("profile_id")
    if isinstance(pid, str) and _PROFILE_ID_RE.match(pid):
        to["profile_id"] = pid
    return to


def _clean_rule(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    to = _clean_target(raw.get("to"))
    if to is None:
        return None
    try:
        if isinstance(raw.get("speaker"), str) and raw["speaker"]:
            return {"speaker": raw["speaker"], "from": float(raw.get("from", 0.0)), "to": to}
        if isinstance(raw.get("source"), str):
            rule: dict[str, Any] = {
                "source": raw["source"], "t_start": float(raw["t_start"]),
                "t_end": float(raw["t_end"]), "ns": "final" if raw.get("ns") == "final" else "live",
                "to": to}
            if isinstance(raw.get("was"), str) and raw["was"]:
                rule["was"] = raw["was"]
            return rule
    except (KeyError, TypeError, ValueError):
        return None
    return None


def read_rules(session_dir: Path) -> list[dict[str, Any]]:
    """The stored corrections in the order they were made (later ones win); [] if none/damaged."""
    raw = _read_json(Path(session_dir) / REASSIGN_NAME).get("rules")
    out = []
    for item in raw if isinstance(raw, list) else []:
        rule = _clean_rule(item)
        if rule is not None:
            out.append(rule)
    return out


def _rule_key(rule: dict[str, Any]) -> tuple | None:
    if "source" not in rule:
        return None
    return (rule["ns"], rule["source"], round(rule["t_start"], 2), round(rule["t_end"], 2),
            rule.get("was"))


def add_rules(session_dir: Path, new: list[dict[str, Any]]) -> int:
    """Append corrections (later ones win). A line correction for the very same line replaces the
    earlier one. Also records the person's name in ``speakers.json`` so the layer shows it.
    Returns the number of rules stored."""
    session_dir = Path(session_dir)
    clean = [r for r in (_clean_rule(x) for x in new) if r is not None]
    if not clean:
        return 0
    with _reassign_lock:
        rules = read_rules(session_dir)
        keys = {k for r in clean if (k := _rule_key(r)) is not None}
        rules = [r for r in rules if _rule_key(r) not in keys] + clean
        if len(rules) > MAX_RULES:
            raise ReassignError("too many corrections in this meeting")
        _write_json(session_dir / REASSIGN_NAME, {"v": 1, "rules": rules})
    labels = SessionLabels(session_dir)
    for rule in clean:
        pid = rule["to"].get("profile_id")
        if pid:
            labels.set_profile_name(pid, rule["to"]["name"])
    return len(clean)


def bind_reassigned_name(session_dir: Path, name: str, profile_id: str, profile_name: str) -> int:
    """A name that was given by hand has a voice profile now: the corrections that point at that
    name point at the person instead. Returns the number of rules changed."""
    session_dir = Path(session_dir)
    changed = 0
    with _reassign_lock:
        rules = read_rules(session_dir)
        for rule in rules:
            to = rule["to"]
            if not to.get("profile_id") and to["name"].casefold() == name.strip().casefold():
                to["profile_id"], to["name"] = profile_id, profile_name
                changed += 1
        if changed:
            _write_json(session_dir / REASSIGN_NAME, {"v": 1, "rules": rules})
    if changed:
        SessionLabels(session_dir).set_profile_name(profile_id, profile_name)
    return changed


def source_pins(session_dir: Path) -> dict[str, dict[str, Any]]:
    """``{source: target}`` of the streams the meeting says hold only one person."""
    from steno import participants  # lazy: keeps this module's imports small

    return participants.read(Path(session_dir)).source_map()


def reassign_targets(session_dir: Path) -> dict[str, dict[str, Any]]:
    """``{target id: {"name", "profile_id"?}}`` of everybody the user's corrections (and the
    one-person streams) point at."""
    out: dict[str, dict[str, Any]] = {}
    for to in source_pins(session_dir).values():
        out[target_id(to)] = to
    for rule in read_rules(session_dir):
        out[target_id(rule["to"])] = rule["to"]
    return out


class _RuleIndex:
    """The corrections of a session, ready to apply to many lines quickly."""

    def __init__(self, rules: list[dict[str, Any]], ns: str,
                 pins: dict[str, dict[str, Any]] | None = None):
        self.ns = ns
        self.pins = pins or {}
        self.speaker = [(i, r) for i, r in enumerate(rules) if "speaker" in r]
        lines = sorted(((r["t_start"], i, r) for i, r in enumerate(rules) if "source" in r),
                       key=lambda x: (x[0], x[1]))
        self._starts = [x[0] for x in lines]
        self._lines = lines
        self._reach = max((r["t_end"] - r["t_start"] for _, _, r in lines), default=0.0)

    def __bool__(self) -> bool:
        return bool(self.speaker or self._lines or self.pins)

    def _line_candidates(self, seg: Segment) -> list[tuple[int, dict[str, Any]]]:
        lo = bisect_left(self._starts, seg.t_start - self._reach - 1.0)
        hi = bisect_right(self._starts, seg.t_end + 1.0)
        return [(i, r) for _, i, r in self._lines[lo:hi]]

    @staticmethod
    def _covers(rule: dict[str, Any], seg: Segment) -> bool:
        if rule["source"] != seg.source:
            return False
        dur = seg.t_end - seg.t_start
        if dur <= 0:
            return rule["t_start"] - _EDGE_S <= seg.t_start <= rule["t_end"] + _EDGE_S
        overlap = min(rule["t_end"], seg.t_end) - max(rule["t_start"], seg.t_start)
        return overlap > 0.5 * dur  # more than half: an even split is nobody's

    def apply(self, seg: Segment, sid: str) -> dict[str, Any] | None:
        """The target the corrections give this line (None: untouched). ``sid`` is the speaker the
        line has before them; a later rule sees the result of an earlier one."""
        hit = None
        pin = self.pins.get(seg.source)
        # A one-person stream: every line is that person. A line that already shows an enrolled
        # person stays untouched; a guest (no profile) always counts as moved, so the voice of
        # their lines can be offered after the meeting like any correction.
        if pin is not None and (sid != target_id(pin) or not pin.get("profile_id")):
            hit = pin
            sid = target_id(pin)
        found = list(self.speaker) if self.ns == "live" else []
        found += [(i, r) for i, r in self._line_candidates(seg) if self._covers(r, seg)]
        for _, rule in sorted(found, key=lambda x: x[0]):
            if "speaker" in rule:
                if sid != rule["speaker"] or seg.t_start < rule["from"] - _EDGE_S:
                    continue
            elif self.ns == "final" and rule["ns"] == "final" and rule.get("was") != sid:
                continue  # a final line's correction only meets the same final speaker
            hit = rule["to"]
            sid = target_id(hit)
        return hit


# --------------------------------------------------------------------------- resolution


def effective_speaker_ids(session_dir: Path, segments: list[Segment]) -> dict[int, str]:
    """seq -> current speaker id (overlay preferred, merges followed). Skips id-less segments.

    This is the speaker the labels say, before the user's corrections (``reassign.json``)."""
    session_dir = Path(session_dir)
    overlay = read_overlay(session_dir)
    data = SessionLabels(session_dir).load()
    out: dict[int, str] = {}
    for seg in segments:
        entry = overlay.get(seg.seq)
        sid = entry["speaker_id"] if entry else seg.speaker_id
        if sid:
            out[seg.seq] = SessionLabels.root(data, sid)
    return out


def _resolve(
    session_dir: Path, segments: list[Segment], ns: str
) -> list[tuple[Segment, str, dict[str, Any] | None]]:
    """``(segment with the current name, speaker id before the user's corrections, target the
    corrections gave it or None)`` for every segment."""
    session_dir = Path(session_dir)
    data = SessionLabels(session_dir).load()
    index = _RuleIndex(read_rules(session_dir), ns, source_pins(session_dir))
    overlay = read_overlay(session_dir) if ns == "live" else {}
    out = []
    for seg in segments:
        entry = overlay.get(seg.seq)
        if entry:
            base = SessionLabels.root(data, entry["speaker_id"])
            name = SessionLabels.display(data, base, fallback=str(entry.get("name", "")))
        elif seg.speaker_id:
            base = SessionLabels.root(data, seg.speaker_id) if ns == "live" else seg.speaker_id
            name = (SessionLabels.display(data, base, fallback=seg.speaker) if ns == "live"
                    else seg.speaker)
        else:
            base, name = "", seg.speaker
        hit = index.apply(seg, base) if index else None
        if hit is not None:
            out.append((replace(seg, speaker=_target_name(data, hit), speaker_id=target_id(hit),
                                provisional=None), base, hit))
        elif entry or seg.speaker_id:
            out.append((replace(seg, speaker=name, speaker_id=base), base, None))
        else:
            out.append((seg, base, None))
    return out


def resolve_segments(session_dir: Path, segments: list[Segment]) -> list[Segment]:
    """Segments with ``speaker`` replaced by the current display name.

    Order of preference: refine overlay, then the live ``speaker_id``, then the label
    that was written with the segment (legacy files, speakers disabled); the user's corrections
    (``reassign.json``) come last and win.
    """
    return [r[0] for r in _resolve(session_dir, segments, "live")]


def resolve_final(session_dir: Path, segments: list[Segment]) -> list[Segment]:
    """Lines of ``final.jsonl`` with the user's corrections applied (its own labels stay as
    finalize wrote them otherwise)."""
    if not (Path(session_dir) / REASSIGN_NAME).is_file() and not source_pins(session_dir):
        return segments
    return [r[0] for r in _resolve(session_dir, segments, "final")]


def reassigned_lines(
    session_dir: Path, segments: list[Segment]
) -> list[tuple[Segment, str, dict[str, Any]]]:
    """The live lines the user's corrections moved: ``(resolved line, speaker before, target)``."""
    return [(seg, base, hit) for seg, base, hit in _resolve(session_dir, segments, "live")
            if hit is not None]


def regenerate_markdown(session_dir: Path) -> bool:
    """Rewrite ``transcript.md`` with current names. False if it is locked (still recording)."""
    session_dir = Path(session_dir)
    segments = resolve_segments(session_dir, read_best(session_dir))
    text = "".join(format_line(s) + "\n\n" for s in segments)
    try:
        atomic_write_text(session_dir / MARKDOWN_NAME, text)
    except PermissionError:  # the live writer holds the file open on Windows
        (session_dir / (MARKDOWN_NAME + ".tmp")).unlink(missing_ok=True)
        return False
    return True
