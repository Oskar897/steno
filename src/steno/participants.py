"""Who is in a meeting: the session's participant list (``participants.json``).

A small plain-text file in the session directory (no biometric data, only voice profile ids)::

    {"v": 1, "profiles": ["1a2b3c4d", "5e6f7a8b"], "guests": ["Dana"], "count": 4}

``profiles`` are the enrolled people expected in the meeting; ``guests`` are people who are in
the meeting but have no voice profile (names only, never a voice); ``count`` is the expected
number of speakers (optional, may be larger than both lists). ``excluded`` (only written when
non-empty) lists enrolled people who must not be matched in this meeting: the user said a speaker
the recognition took for them was somebody else (reassign speaker, ``steno.labels``).
``sources`` (only written when non-empty) says that one audio stream holds exactly one person,
e.g. a two-person call where the microphone is only the user and the system audio only the other
side::

    "sources": {"mic": {"name": "Alice", "profile_id": "1a2b3c4d"}, "loopback": {"name": "Dana"}}

Every line of that stream is then that person (live, refined and final, see ``steno.labels``),
the live tracker skips speaker recognition for it, and a correction by hand still wins. No profiles
and no guests means "anybody": live recognition and finalize then match against every voice
profile, exactly as without the file. Any entry narrows matching to the listed profiles (a list
of guests only means "no profiles": a stranger must not be mistaken for an unrelated enrolled
person), which makes a small meeting much less error-prone. The file is read while recording
(every few seconds), so it can change during the meeting.

Reads never raise (a damaged file is the same as no file); writes are atomic and serialised
inside this process, so the UI thread and the engine thread cannot tear it.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from steno.transcript import atomic_write_text

NAME = "participants.json"
MAX_COUNT = 20
MAX_PROFILES = 50
MAX_GUESTS = 20
MAX_GUEST_LEN = 60
_ID_RE = re.compile(r"^[0-9a-f]{8}$")
_GUEST_RE = re.compile(r"^\w[\w .,'’()\-]*$")
_SOURCE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,19}$")
MAX_SOURCES = 8
_lock = threading.Lock()


def clean_guest(value: Any) -> str | None:
    """A guest's name as it is stored, or None when it is not a usable name: text of 1 to
    ``MAX_GUEST_LEN`` characters (letters, digits, spaces and ``.,'()-``), whitespace collapsed."""
    if not isinstance(value, str):
        return None
    text = " ".join(value.split())
    if not text or len(text) > MAX_GUEST_LEN or not _GUEST_RE.match(text):
        return None
    return text


def same_name(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


@dataclass(frozen=True)
class Participants:
    profiles: tuple[str, ...] = ()
    count: int | None = None
    guests: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()  # profile ids never matched in this meeting
    # (source, {"name", "profile_id"?}): the stream holds only this person
    sources: tuple[tuple[str, dict[str, str]], ...] = ()

    def source_map(self) -> dict[str, dict[str, str]]:
        return {src: dict(to) for src, to in self.sources}

    @property
    def restricts(self) -> bool:
        """True when matching is narrowed to ``profiles`` (any profile or guest is listed; with
        guests only, that means no profile at all)."""
        return bool(self.profiles or self.guests)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"profiles": list(self.profiles), "guests": list(self.guests),
                               "count": self.count}
        if self.excluded:
            out["excluded"] = list(self.excluded)
        if self.sources:
            out["sources"] = self.source_map()
        return out


def clean_source_target(raw: Any) -> dict[str, str] | None:
    """``{"name", "profile_id"?}`` of the one person in a stream, or None when not usable."""
    if not isinstance(raw, dict):
        return None
    name = clean_guest(raw.get("name"))
    if name is None:
        return None
    to = {"name": name}
    pid = raw.get("profile_id")
    if isinstance(pid, str) and _ID_RE.match(pid):
        to["profile_id"] = pid
    return to


def _clean_sources(raw: Any) -> tuple[tuple[str, dict[str, str]], ...]:
    items = raw.items() if isinstance(raw, dict) else raw if isinstance(raw, (list, tuple)) else ()
    out: dict[str, dict[str, str]] = {}
    for item in items:
        try:
            src, to = item
        except (TypeError, ValueError):
            continue
        clean = clean_source_target(to)
        if isinstance(src, str) and _SOURCE_RE.match(src) and clean is not None:
            out[src] = clean
    return tuple(out.items())[:MAX_SOURCES]


def _clean(profiles: Iterable[Any], count: Any, guests: Iterable[Any] = (),
           excluded: Iterable[Any] = (), sources: Any = ()) -> Participants:
    out: dict[str, None] = {}
    for p in excluded:
        if isinstance(p, str) and _ID_RE.match(p):
            out.setdefault(p)
    seen: dict[str, None] = {}
    for p in profiles:
        if isinstance(p, str) and _ID_RE.match(p) and p not in out:
            seen.setdefault(p)
    n = None
    if isinstance(count, int) and not isinstance(count, bool) and 1 <= count <= MAX_COUNT:
        n = count
    names: dict[str, str] = {}
    for g in guests:
        name = clean_guest(g)
        if name is not None:
            names.setdefault(name.casefold(), name)
    return Participants(tuple(seen)[:MAX_PROFILES], n, tuple(names.values())[:MAX_GUESTS],
                        tuple(out)[:MAX_PROFILES], _clean_sources(sources))


def path_of(session_dir: Path) -> Path:
    return Path(session_dir) / NAME


def read(session_dir: Path) -> Participants:
    """The session's participants; empty (everybody) when the file is missing or damaged."""
    try:
        data = json.loads(path_of(session_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Participants()
    if not isinstance(data, dict):
        return Participants()
    profiles, guests = data.get("profiles"), data.get("guests")  # no "guests" key: an older file
    excluded = data.get("excluded")
    return _clean(profiles if isinstance(profiles, list) else [], data.get("count"),
                  guests if isinstance(guests, list) else [],
                  excluded if isinstance(excluded, list) else [], data.get("sources"))


def exists(session_dir: Path) -> bool:
    return path_of(session_dir).is_file()


def write(session_dir: Path, participants: Participants) -> Participants:
    """Store ``participants`` (cleaned). Returns what was written."""
    clean = _clean(participants.profiles, participants.count, participants.guests,
                   participants.excluded, participants.sources)
    data = {"v": 1, **clean.to_json()}
    atomic_write_text(path_of(session_dir), json.dumps(data, indent=2) + "\n")
    return clean


def signature(session_dir: Path) -> tuple[int, int] | None:
    """Cheap change detector (mtime, size); None when there is no file."""
    try:
        st = path_of(session_dir).stat()
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


def update(
    session_dir: Path,
    *,
    profiles: Iterable[str] | None = None,
    add: str | None = None,
    remove: str | None = None,
    count: int | None = None,
    clear_count: bool = False,
    guests: Iterable[str] | None = None,
    add_guest: str | None = None,
    remove_guest: str | None = None,
    exclude: str | None = None,
    sources: dict[str, dict[str, str] | None] | None = None,
) -> Participants:
    """Read-modify-write: replace the lists (``profiles``, ``guests``), add or remove one profile
    id or guest name, set (or clear) the expected count, keep one person out of the matching
    (``exclude``; putting them in the list again, ``add`` / ``profiles``, lifts it), say who the
    one person in a stream is (``sources``: source -> target, None clears it). Anything not
    mentioned stays as it was."""
    with _lock:
        cur = read(session_dir)
        ids = list(cur.profiles if profiles is None else profiles)
        if add is not None and add not in ids:
            ids.append(add)
        if remove is not None:
            ids = [p for p in ids if p != remove]
        names = list(cur.guests if guests is None else guests)
        if add_guest is not None and not any(same_name(g, add_guest) for g in names):
            names.append(add_guest)
        if remove_guest is not None:
            names = [g for g in names if not same_name(g, remove_guest)]
        n = None if clear_count else (count if count is not None else cur.count)
        out = [p for p in cur.excluded if p not in ids]  # a person put back in is matched again
        if exclude is not None and exclude not in out:
            out.append(exclude)
            ids = [p for p in ids if p != exclude]
        pins = cur.source_map()
        for src, to in (sources or {}).items():
            if to is None:
                pins.pop(src, None)
            else:
                pins[src] = to
        return write(session_dir, Participants(tuple(ids), n, tuple(names), tuple(out),
                                               _clean_sources(pins)))


def restrict(profiles: list, participants: Participants) -> list:
    """``profiles`` (objects with an ``id``) narrowed to the participants; all when no list. A list
    of guests only keeps nobody. People the meeting excludes are never kept."""
    out = set(participants.excluded)
    if not participants.restricts:
        return [p for p in profiles if p.id not in out]
    keep = set(participants.profiles) - out
    return [p for p in profiles if p.id in keep]
