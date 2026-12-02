"""Pending voice-profile updates of a session: candidates that wait for your confirmation.

With ``[profiles] update = "ask"`` (the default) a finished session does not change any profile:
``SpeakerTracker.close`` only stores which new voice samples it *would* add to the people it
recognised. If the recognition was wrong the wrong voice would otherwise be learnt, so the app
shows "Update voice profiles from this meeting?" and applies (or drops) them on request.

Two files in the session directory::

    profile-updates.bin    ENCRYPTED (steno.secure): per profile id the candidate embeddings
    profile-updates.json   plain summary without any embedding (see ``summary``)

The summary is only what the notice shows: profile id, name, number of samples, seconds of
speech recognised. Everything else (the embeddings are voiceprints) stays in the ``.bin``.

A *guest* (a person named in ``participants.json`` without a voice profile, see
``steno.participants``) can also be pending: ``guest`` is true, the id is ``g`` + 8 hex digits
of the name (``guest_id``), and applying it creates a new profile of that name (or extends the
profile that has the name by now). A guest's candidates carry a ``reason`` when there is too
little speech to learn from: the notice shows them disabled and they can only be skipped.
Reads never raise for a missing or damaged file; a damaged ``.bin`` is the same as nothing
pending. Deleting the session deletes both files with it.
"""

from __future__ import annotations

import hashlib
import io
import json
import threading
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from steno.profiles import Profile, ProfileStore, _normalise_rows
from steno.secure import SecureStorageError, read_protected, write_protected
from steno.transcript import atomic_write_text

DATA_NAME = "profile-updates.bin"
SUMMARY_NAME = "profile-updates.json"
_lock = threading.Lock()


@dataclass(frozen=True)
class Pending:
    """The candidates of one person from one session."""

    profile_id: str
    name: str
    seconds: float  # speech the session recognised as this person
    embeddings: np.ndarray  # (n, dim) float32, L2-normalised rows
    guest: bool = False  # a new person (no profile yet); ``profile_id`` is then ``guest_id(name)``
    reason: str = ""  # guests only: why it cannot be applied (too little speech)

    @property
    def samples(self) -> int:
        return len(self.embeddings)


def guest_id(name: str) -> str:
    """Stable id of a guest in the notice: ``g`` + 8 hex digits of the case-folded name."""
    return "g" + hashlib.sha1(name.strip().casefold().encode("utf-8")).hexdigest()[:8]


def _data_path(session_dir: Path) -> Path:
    return Path(session_dir) / DATA_NAME


def _summary_path(session_dir: Path) -> Path:
    return Path(session_dir) / SUMMARY_NAME


def write(session_dir: Path, items: list[Pending]) -> None:
    """Store ``items`` as the session's pending updates (replacing earlier ones); no items
    removes the files."""
    items = [i for i in items if i.samples]
    with _lock:
        _write(session_dir, items)


def _write(session_dir: Path, items: list[Pending]) -> None:
    if not items:
        _remove(session_dir)
        return
    arrays = {f"emb_{i.profile_id}": _normalise_rows(i.embeddings) for i in items}
    meta = {"v": 1, "profiles": {
        i.profile_id: {"name": i.name, "seconds": round(i.seconds, 1), "guest": i.guest,
                       "reason": i.reason} for i in items}}
    buf = io.BytesIO()
    np.savez(buf, meta=np.array(json.dumps(meta)), **arrays)
    write_protected(_data_path(session_dir), buf.getvalue())
    summary = {"v": 1, "profiles": [
        {"id": i.profile_id, "name": i.name, "samples": i.samples,
         "seconds": round(i.seconds, 1), **({"guest": True, "reason": i.reason} if i.guest else {})}
        for i in items]}
    atomic_write_text(_summary_path(session_dir), json.dumps(summary, indent=2) + "\n")


def _remove(session_dir: Path) -> None:
    for path in (_data_path(session_dir), _summary_path(session_dir)):
        try:
            path.unlink()
        except FileNotFoundError:
            pass


def write_people(session_dir: Path, items: list[Pending]) -> None:
    """Like ``write`` for the enrolled people, but the pending guests stay as they are."""
    items = [i for i in items if i.samples and not i.guest]
    with _lock:
        _write(session_dir, items + [g for g in load(session_dir) if g.guest])


def put_guest(session_dir: Path, item: Pending) -> None:
    """Add (or replace) the pending voice of one guest; the other pending entries stay."""
    if not item.guest or not item.samples:
        raise ValueError("put_guest needs a guest with samples")
    with _lock:
        rest = [i for i in load(session_dir) if i.profile_id != item.profile_id]
        _write(session_dir, rest + [item])


def discard_people(session_dir: Path, profile_ids: set[str]) -> int:
    """Drop the pending samples of these enrolled people (the guests stay). Returns how many
    entries went."""
    if not profile_ids:
        return 0
    with _lock:
        items = load(session_dir)
        keep = [i for i in items if i.guest or i.profile_id not in profile_ids]
        if len(keep) != len(items):
            _write(session_dir, keep)
        return len(items) - len(keep)


def discard(session_dir: Path, ids: set[str]) -> int:
    """Drop the pending entries with these ids (people and guests alike)."""
    if not ids:
        return 0
    with _lock:
        items = load(session_dir)
        keep = [i for i in items if i.profile_id not in ids]
        if len(keep) != len(items):
            _write(session_dir, keep)
        return len(items) - len(keep)


def discard_matching(session_dir: Path, profile_id: str, vectors: np.ndarray,
                     min_cos: float = 0.9999) -> int:
    """Drop the pending samples of an enrolled person that are (the same) window embeddings as
    ``vectors``: voice the recognition took for them in lines that were corrected to somebody
    else. Returns the number of samples dropped."""
    if len(vectors) == 0:
        return 0
    with _lock:
        items = load(session_dir)
        dropped = 0
        out = []
        for item in items:
            if item.guest or item.profile_id != profile_id:
                out.append(item)
                continue
            sims = _normalise_rows(item.embeddings) @ _normalise_rows(vectors).T
            gone = sims.max(axis=1) >= min_cos
            dropped += int(gone.sum())
            if not gone.all():
                out.append(replace(item, embeddings=item.embeddings[~gone]))
        if dropped:
            _write(session_dir, out)
        return dropped


def clear(session_dir: Path) -> None:
    """Drop every pending update of the session."""
    with _lock:
        _remove(session_dir)


def load(session_dir: Path) -> list[Pending]:
    """The stored candidates ([] when none or unreadable)."""
    path = _data_path(session_dir)
    if not path.is_file():
        return []
    try:
        with np.load(io.BytesIO(read_protected(path)), allow_pickle=False) as npz:
            meta = json.loads(str(npz["meta"]))
            out = []
            for pid, info in meta["profiles"].items():
                emb = np.asarray(npz[f"emb_{pid}"], dtype=np.float32)
                if len(emb):
                    out.append(Pending(str(pid), str(info.get("name", "")),
                                       float(info.get("seconds", 0.0)), emb,
                                       bool(info.get("guest", False)),
                                       str(info.get("reason", ""))))
            return out
    except (SecureStorageError, OSError, KeyError, ValueError):
        return []


def summary(session_dir: Path) -> list[dict[str, Any]]:
    """The plain summary: ``[{id, name, samples, seconds, guest, reason}]`` ([] when nothing is
    pending). Never touches the encrypted file."""
    try:
        data = json.loads(_summary_path(session_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    rows = data.get("profiles") if isinstance(data, dict) else None
    out = []
    for r in rows if isinstance(rows, list) else []:
        if isinstance(r, dict) and isinstance(r.get("id"), str):
            row = {"id": r["id"], "name": str(r.get("name", "")),
                   "samples": int(r.get("samples", 0)),
                   "seconds": float(r.get("seconds", 0.0))}
            if r.get("guest"):  # people (the usual row) carry no extra keys
                row.update(guest=True, reason=str(r.get("reason", "")))
            out.append(row)
    return out


def prune(session_dir: Path, store: ProfileStore) -> list[dict[str, Any]]:
    """``summary`` after dropping people who no longer exist; current names are used (a person
    may have been renamed since the meeting). A guest row gets ``existing``: the name of the
    profile that carries the same name by now (then applying adds to it), else None."""
    rows = summary(session_dir)
    if not rows:
        return []
    profiles = store.list()
    names = {p.id: p.name for p in profiles}
    live = [r for r in rows if r.get("guest") or r["id"] in names]
    renamed = any(not r.get("guest") and names[r["id"]] != r["name"] for r in live)
    if len(live) != len(rows) or renamed:
        with _lock:
            keep = [replace(i, name=i.name if i.guest else names[i.profile_id])
                    for i in load(session_dir) if i.guest or i.profile_id in names]
            _write(session_dir, keep)
        rows = summary(session_dir)
    by_name = {p.name.casefold(): p.name for p in profiles}
    for r in rows:
        if r.get("guest"):
            r["existing"] = by_name.get(r["name"].casefold())
    return rows


def resolve(
    session_dir: Path,
    store: ProfileStore,
    *,
    apply: list[str] | None = None,
    skip: list[str] | None = None,
    created: dict[str, Profile] | None = None,
) -> dict[str, int]:
    """Apply the pending samples of the ids in ``apply`` and discard those of ``skip`` (and of
    people who no longer exist). Applied or skipped data is deleted; the rest stays pending.
    Returns ``{id: samples added}`` for the applied people. A guest creates a new profile of its
    name, or extends the one that has the name by now; ``created`` (when given) receives the
    resulting profile of every applied guest. A guest with a ``reason`` is never applied."""
    apply, skip = set(apply or ()), set(skip or ())
    added: dict[str, int] = {}
    with _lock:
        items = load(session_dir)
        existing = {p.id for p in store.list()}
        keep: list[Pending] = []
        for item in items:
            pid = item.profile_id
            if item.guest:
                if pid in apply and not item.reason:
                    same = store.find_by_name(item.name)
                    tag = Path(session_dir).name  # a deliberate choice, like naming a speaker
                    profile = (store.add_embeddings(same.id, item.embeddings, tag)
                               if same is not None else
                               store.create(item.name, item.embeddings, tag))
                    added[pid] = item.samples
                    if created is not None:
                        created[pid] = profile
                elif pid not in skip:
                    keep.append(item)  # not chosen, or not applicable (a reason): stays pending
                continue
            if pid not in existing:
                continue  # the person was deleted meanwhile
            if pid in apply:
                store.add_embeddings(pid, item.embeddings, f"auto:{Path(session_dir).name}")
                added[pid] = item.samples
            elif pid not in skip:
                keep.append(item)
        _write(session_dir, keep)
    return added
