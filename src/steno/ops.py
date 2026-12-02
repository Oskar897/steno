"""Explicit speaker operations: enrol, name a session speaker, refine a session.

These are the only code paths that change voice profiles (the live engine never
does) and the only ones that write ``labels.json`` / name entries in
``speakers.json``. They have no CLI or audio-device dependencies so they can be
tested with synthetic embeddings.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from steno import labels as lab
from steno import participants, profile_updates, transcript
from steno.cluster import cluster_embeddings
from steno.config import SpeakersConfig
from steno.profile_updates import Pending, guest_id
from steno.profiles import (
    MAX_EMBEDDINGS,
    Profile,
    ProfileStore,
    SessionEmbeddings,
    SessionWindows,
    WindowSet,
    now_iso,
    prune_redundant,
)
from steno.speakers import Embedder, ProfileMatcher, l2_normalize
from steno.vad import SileroVad, SpeechProbModel, SpeechSegmenter, VadParams
from steno.windows import window_spans

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
NAME_MIN_SEGMENT_S = 2.0  # `steno name` only learns from segments at least this long


class OpsError(ValueError):
    """A user-facing problem with an operation (nothing was changed)."""


# --------------------------------------------------------------------------- enrol


@dataclass(frozen=True)
class EnrollResult:
    profile: Profile
    created: bool
    used: int  # windows embedded and kept this time
    total: int  # embeddings now in the profile
    speech_s: float = 0.0  # speech found in the recording
    dropped: int = 0  # outlier windows left out


#: Enrolment recordings with less speech than this give a thin, noisy profile.
ENROLL_SUGGESTED_SPEECH_S = 30.0


def drop_outliers(emb: np.ndarray, sigma: float = 2.0, min_keep: int = 5) -> np.ndarray:
    """Boolean keep-mask: drop embeddings whose cosine to the mean is below mean - sigma * std.

    Throat clearing, a cough or a second voice show up as windows far from the rest.
    Fewer than ``min_keep`` embeddings are all kept.
    """
    n = len(emb)
    keep = np.ones(n, dtype=bool)
    if n < min_keep or sigma <= 0:
        return keep
    unit = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    centre = unit.mean(axis=0)
    centre /= max(float(np.linalg.norm(centre)), 1e-12)
    sims = unit @ centre
    return sims >= sims.mean() - sigma * sims.std()


def enroll_audio(
    audio: np.ndarray,
    name: str,
    store: ProfileStore,
    embedder: Embedder,
    *,
    min_chunk_s: float = 1.0,
    window_s: float = 2.5,
    hop_s: float = 1.0,
    outlier_sigma: float = 2.0,
    vad_factory: Callable[[], SpeechProbModel] = SileroVad,
) -> EnrollResult:
    """Embed windows of the speech in ``audio`` (one person talking) into a new or existing profile.

    The speech is cut into ``window_s`` windows every ``hop_s`` (many overlapping
    embeddings per minute instead of a handful of long ones), outliers are dropped, and
    the profile keeps at most 30 of them (the most redundant go first).
    """
    segmenter = SpeechSegmenter(vad_factory(), VadParams())
    utterances = segmenter.feed(np.asarray(audio, dtype=np.float32)) + segmenter.flush()
    chunks = [u for u in utterances if u.duration >= min_chunk_s]
    if not chunks:
        raise OpsError(
            f"no speech of at least {min_chunk_s:g} s found; speak continuously and close to "
            "the microphone"
        )
    vectors = []
    for u in chunks:
        for a, b in window_spans(u.duration, window_s, hop_s, min_chunk_s):
            vectors.append(embedder.embed(u.audio[int(a * SAMPLE_RATE) : int(b * SAMPLE_RATE)]))
    embeddings = np.vstack(vectors)
    keep = drop_outliers(embeddings, outlier_sigma)
    embeddings = embeddings[keep]
    tag = f"enroll:{now_iso()}"
    existing = store.find_by_name(name)
    if existing is None:
        profile = store.create(name, embeddings, tag)
    else:
        profile = store.add_embeddings(existing.id, embeddings, tag)
    speech_s = float(sum(u.duration for u in chunks))
    return EnrollResult(
        profile, existing is None, len(embeddings), len(profile.embeddings), speech_s,
        int((~keep).sum()),
    )


# --------------------------------------------------------------------------- name


@dataclass(frozen=True)
class NameResult:
    cluster_id: str
    profile: Profile
    created: bool
    used: int  # segments (>= 2 s) that contributed embeddings
    skipped: int  # segments of the cluster that were too short or had no embedding
    markdown_updated: bool


def name_cluster(
    session_dir: Path,
    spec: str,
    name: str,
    store: ProfileStore,
    *,
    min_segment_s: float = NAME_MIN_SEGMENT_S,
) -> NameResult:
    """Give a session cluster ("Speaker 2" / "S2") a name and learn it as a profile."""
    session_dir = Path(session_dir)
    name = name.strip()
    cluster = lab.parse_cluster_spec(spec)
    if cluster is None:
        raise OpsError(f"not a speaker cluster: {spec!r} (use e.g. S2 or \"Speaker 2\")")
    if not name:
        raise OpsError("name must not be empty")
    session_labels = lab.SessionLabels(session_dir)
    cluster = session_labels.resolve_root(cluster)
    if cluster.startswith(lab.PROFILE_PREFIX):  # live recognition bound it to an enrolled person
        raise OpsError(
            f"{spec} was recognised as {session_labels.display_name(cluster)!r} (an enrolled "
            "voice profile); there is nothing to name. Rename the person with `steno rename`."
        )

    segments = transcript.read_segments(session_dir)
    emb = SessionEmbeddings.load(session_dir)
    ids = lab.effective_speaker_ids(session_dir, segments)
    members = [s for s in segments if ids.get(s.seq) == cluster]
    if not members:
        known = sorted({i for i in ids.values() if lab.cluster_number(i) is not None})
        raise OpsError(
            f"session has no segments for {cluster}; clusters: {', '.join(known) or '-'}"
        )
    usable = [s for s in members if s.seq in emb and (s.t_end - s.t_start) >= min_segment_s]
    if not usable:
        raise OpsError(
            f"{cluster} has no embedded segments of at least {min_segment_s:g} s to learn from"
        )
    vectors = np.vstack([emb[s.seq] for s in usable])
    tag = session_dir.name
    existing = store.find_by_name(name)
    if existing is None:
        profile = store.create(name, vectors, tag)
    else:
        profile = store.add_embeddings(existing.id, vectors, tag)
    session_labels.set_cluster_name(cluster, profile.name, profile.id)
    md = lab.regenerate_markdown(session_dir)
    return NameResult(
        cluster, profile, existing is None, len(usable), len(members) - len(usable), md
    )


@dataclass(frozen=True)
class FinalNameResult:
    final_id: str
    live_cluster: str | None  # the live cluster the name was attached to (carried by finalize)
    profile: Profile | None  # set when the voice was learned
    created: bool
    windows: int  # voice windows learned from


FINAL_NAME_MIN_WINDOWS = 3  # fewer windows than this: too little voice to learn a profile from


def name_final_speaker(
    session_dir: Path,
    final_id: str,
    name: str,
    store: ProfileStore | None = None,
    *,
    save_profile: bool = False,
) -> FinalNameResult:
    """Name a speaker of the *final* transcript (``steno finalize``).

    Final labels are rebuilt by every finalize run, so the name is attached to the live cluster
    whose lines overlap this final speaker's turns the most (finalize carries names of live
    clusters over). With ``save_profile`` the voice is learned from the live window embeddings
    inside the final speaker's turns, not from the live cluster: live clusters can mix voices,
    which is what finalize corrects.
    """
    from steno import finalize as fz

    session_dir = Path(session_dir)
    name = name.strip()
    if not name:
        raise OpsError("name must not be empty")
    turns = [s for s in fz.read_final(session_dir) if s.speaker_id == final_id]
    if not turns:
        raise OpsError(f"the final transcript has no speaker {final_id}")
    live = transcript.read_segments(session_dir)
    ids = lab.effective_speaker_ids(session_dir, live)
    overlap: dict[str, float] = {}
    for seg in live:
        sid = ids.get(seg.seq)
        if sid is None or lab.cluster_number(sid) is None:
            continue
        for t in turns:
            if t.source == seg.source:
                ov = min(t.t_end, seg.t_end) - max(t.t_start, seg.t_start)
                if ov > 0:
                    overlap[sid] = overlap.get(sid, 0.0) + ov
    cluster = max(overlap, key=overlap.get) if overlap else None

    profile, created, used = None, False, 0
    if save_profile:
        if store is None:
            raise OpsError("no profile store")
        vectors = _turn_windows(session_dir, turns)
        if len(vectors) < FINAL_NAME_MIN_WINDOWS:
            raise OpsError(
                f"too little clear speech from {final_id} to learn the voice "
                f"({len(vectors)} window(s)); name it without remembering the voice, or add "
                "the person with a voice sample in People")
        emb = vectors[drop_outliers(vectors)]
        existing = store.find_by_name(name)
        if existing is None:
            profile, created = store.create(name, emb, session_dir.name), True
        else:
            profile = store.add_embeddings(existing.id, emb, session_dir.name)
        used = len(emb)
    if cluster is not None:
        session_labels = lab.SessionLabels(session_dir)
        session_labels.set_cluster_name(session_labels.resolve_root(cluster), name,
                                        profile.id if profile is not None else None)
        lab.regenerate_markdown(session_dir)
    elif profile is None:
        raise OpsError(f"no live lines overlap {final_id}; nothing to attach the name to")
    return FinalNameResult(final_id, cluster, profile, created, used)


def _turn_windows(session_dir: Path, turns: list) -> np.ndarray:
    """Live window embeddings that lie inside ``turns`` (final segments of one speaker)."""
    win = SessionWindows.load(session_dir)
    vectors = []
    if win is not None:
        for i in range(len(win)):
            for t in turns:
                if (win.stream[i] == t.source and win.t0[i] >= t.t_start - 0.1
                        and win.t1[i] <= t.t_end + 0.1):
                    vectors.append(win.emb[i])
                    break
    return np.vstack(vectors) if vectors else np.zeros((0, 0), dtype=np.float32)


# --------------------------------------------------------------------------- guests

#: A guest's voice is only offered as a new profile with at least this much speech (the same
#: bar ``[profiles] auto_update_min_s`` sets for learning from a recognised person).
GUEST_MIN_SPEECH_S = 15.0
GUEST_KEEP_WINDOWS = 150  # windows kept before the redundancy pruning (keeps it fast)


def guest_candidate(
    name: str, vectors: np.ndarray, seconds: float, min_s: float = GUEST_MIN_SPEECH_S
) -> Pending | None:
    """The pending voice of a guest from the window embeddings of the speaker that was named
    after them: outliers dropped, at most ``MAX_EMBEDDINGS`` diverse windows kept. None when
    there is nothing at all; with too little speech the item carries a ``reason`` and cannot be
    applied (the notice shows it disabled)."""
    if len(vectors) == 0:
        return None
    emb = vectors[drop_outliers(vectors)]
    if len(emb) > GUEST_KEEP_WINDOWS:  # evenly spread, then the usual redundancy pruning
        emb = emb[np.linspace(0, len(emb) - 1, GUEST_KEEP_WINDOWS).astype(int)]
    emb, _ = prune_redundant(emb, [""] * len(emb), MAX_EMBEDDINGS)
    reason = ""
    if seconds < min_s:
        reason = f"only {seconds:.0f} s of speech, {min_s:.0f} s are needed"
    elif len(emb) < FINAL_NAME_MIN_WINDOWS:
        reason = "too few clear voice windows"
    return Pending(guest_id(name), name, seconds, emb, guest=True, reason=reason)


def cluster_voice(session_dir: Path, cluster: str) -> tuple[np.ndarray, float]:
    """Window embeddings and speech seconds of a live cluster (the lines that resolve to it); the
    per-line embeddings (segments of at least ``NAME_MIN_SEGMENT_S``) for sessions without
    windows. ``(empty, 0)`` when there is nothing."""
    session_dir = Path(session_dir)
    segments = transcript.read_segments(session_dir)
    ids = lab.effective_speaker_ids(session_dir, segments)
    return _voice_of(session_dir, [s for s in segments if ids.get(s.seq) == cluster])


def _voice_of(session_dir: Path, members: list[transcript.Segment]) -> tuple[np.ndarray, float]:
    """Window embeddings (else per-line embeddings) inside the live lines ``members`` and the
    seconds of speech they hold."""
    seconds = float(sum(max(0.0, s.t_end - s.t_start) for s in members))
    windows = SessionWindows.load(session_dir)
    if windows is not None and len(windows) and members:
        owners = _window_owners(members, windows)
        picked = sorted({i for idx in owners.values() for i in idx})
        return (windows.emb[picked] if picked else np.zeros((0, 0), dtype=np.float32)), seconds
    emb = SessionEmbeddings.load(session_dir)
    rows = [emb[s.seq] for s in members
            if s.seq in emb and s.t_end - s.t_start >= NAME_MIN_SEGMENT_S]
    return (np.vstack(rows) if rows else np.zeros((0, 0), dtype=np.float32)), seconds


def named_guest_clusters(session_dir: Path, guests: list[str]) -> dict[str, str]:
    """``{guest name: live cluster id}`` for the guests that a live cluster has been named after
    (label layer only: a cluster tied to a voice profile is a person, not a guest)."""
    data = lab.SessionLabels(Path(session_dir)).load()
    out: dict[str, str] = {}
    for cid, entry in data["clusters"].items():
        name = str(entry.get("name") or "")
        if not name or entry.get("profile_id"):
            continue
        for g in guests:
            if g.strip().casefold() == name.strip().casefold():
                out.setdefault(g, cid)
    return out


def sync_guest_voices(
    session_dir: Path, guests: list[str], min_s: float = GUEST_MIN_SPEECH_S, *,
    refresh: bool = False,
) -> list[str]:
    """Store the pending voice (``profile_updates``, encrypted) of every guest that a live
    cluster is named after and that has no pending entry yet (``refresh``: replace an existing
    entry, e.g. after the guest was assigned to another speaker). Returns the names stored."""
    already = {r["id"] for r in profile_updates.summary(session_dir)}
    stored = []
    for guest, cluster in named_guest_clusters(session_dir, guests).items():
        if guest_id(guest) in already and not refresh:
            continue
        vectors, seconds = cluster_voice(session_dir, cluster)
        item = guest_candidate(guest, vectors, seconds, min_s)
        if item is not None:
            profile_updates.put_guest(session_dir, item)
            stored.append(guest)
    return stored


def guest_voice_of_final(
    session_dir: Path, final_id: str, name: str, min_s: float = GUEST_MIN_SPEECH_S
) -> Pending | None:
    """The pending voice of a guest from a speaker of the *final* transcript (the windows inside
    that speaker's turns, as ``name_final_speaker`` collects them)."""
    from steno import finalize as fz

    turns = [s for s in fz.read_final(Path(session_dir)) if s.speaker_id == final_id]
    seconds = float(sum(max(0.0, t.t_end - t.t_start) for t in turns))
    return guest_candidate(name, _turn_windows(Path(session_dir), turns), seconds, min_s)


# --------------------------------------------------------------------------- reassign


def reassigned_voice(session_dir: Path, key: str) -> tuple[np.ndarray, float]:
    """Voice windows and speech seconds of the live lines the user moved to the target ``key``
    (``labels.target_id``): only those lines, not the rest of the speaker they came from."""
    session_dir = Path(session_dir)
    moved = lab.reassigned_lines(session_dir, transcript.read_segments(session_dir))
    return _voice_of(session_dir, [seg for seg, _, hit in moved if lab.target_id(hit) == key])


def sync_reassigned_voices(
    session_dir: Path, min_s: float = GUEST_MIN_SPEECH_S, *, only: set[str] | None = None
) -> list[str]:
    """Keep, for everybody the user moved lines to (``reassign.json``), the voice of exactly those
    lines as a pending update (encrypted, nothing is learnt until the user confirms). A new name
    or guest becomes "Save voice for <Name>", an enrolled person "Add these samples to <Name>"
    (both are guest-style entries: applying creates the profile or extends the one of that name).
    ``only``: target ids to refresh. A target that has no usable voice any more loses its entry.
    Returns the names stored."""
    session_dir = Path(session_dir)
    data = lab.SessionLabels(session_dir).load()
    stored: list[str] = []
    for key, to in lab.reassign_targets(session_dir).items():
        if only is not None and key not in only:
            continue
        name = lab._target_name(data, to)
        vectors, seconds = reassigned_voice(session_dir, key)
        item = guest_candidate(name, vectors, seconds, min_s)
        if item is not None and not item.reason:
            profile_updates.put_guest(session_dir, item)
            stored.append(name)
        elif not named_guest_clusters(session_dir, [name]):  # a cluster named so keeps its own
            profile_updates.discard(session_dir, {guest_id(name)})
    return stored


def clean_pending(session_dir: Path) -> None:
    """Take voice that the recognition took for the wrong person out of the pending updates:
    everything of a person the meeting excludes, and the windows of lines that were moved from
    them to somebody else."""
    session_dir = Path(session_dir)
    profile_updates.discard_people(session_dir, set(participants.read(session_dir).excluded))
    pending = {i.profile_id for i in profile_updates.load(session_dir) if not i.guest}
    if not pending:
        return
    moved = lab.reassigned_lines(session_dir, transcript.read_segments(session_dir))
    for pid in pending:
        lost = [seg for seg, base, hit in moved
                if base == lab.PROFILE_PREFIX + pid and lab.target_id(hit) != base]
        if lost:
            vectors, _ = _voice_of(session_dir, lost)
            profile_updates.discard_matching(session_dir, pid, vectors)


def regenerate_markdown_files(session_dir: Path) -> None:
    """Rewrite ``transcript.md``, ``final.md`` and ``clean.md`` with the current names (a
    locked file, e.g. while recording, is skipped)."""
    from steno import clean as cl
    from steno import finalize as fz
    from steno import llm

    session_dir = Path(session_dir)
    lab.regenerate_markdown(session_dir)
    try:
        if fz.has_final(session_dir):
            fz.write_final_markdown(session_dir)
        source, _ = llm.load_source_transcript(session_dir)
        cleaned = cl.clean_overlay(session_dir, source) if source else None
        if cleaned is not None:
            transcript.atomic_write_text(
                session_dir / cl.CLEAN_MARKDOWN_NAME,
                "".join(transcript.format_line(s) + "\n\n" for s in cleaned))
    except PermissionError as exc:  # a file is open in another program: the next run rewrites it
        log.warning("Could not rewrite the final transcript files of %s (%s)",
                    session_dir.name, exc)


# --------------------------------------------------------------------------- refine


@dataclass
class RefineResult:
    segments: int
    embedded: int
    speakers: list[tuple[str, str, int]] = field(default_factory=list)  # (id, name, segments)
    markdown_updated: bool = True


def refine_session(
    session_dir: Path,
    cfg: SpeakersConfig,
    store: ProfileStore,
    *,
    num_speakers: int | None = None,
) -> RefineResult:
    """Offline re-labelling: cluster the whole session, then match clusters to profiles.

    The window embeddings of the live run (``windows.bin``) are clustered together with
    spectral clustering and an eigengap speaker-count estimate (or ``num_speakers``);
    tiny clusters are reassigned to the nearest large one (``steno.cluster``). Each
    transcript segment then takes the majority label of the windows inside it. Sessions
    recorded before windows existed fall back to one embedding per segment.

    Writes ``labels.json`` (the overlay readers prefer over live labels), replaces the
    cluster namespace in ``speakers.json`` (unmatched clusters become S1, S2, ... in
    order of first appearance, names given to clusters earlier are dropped but live on
    in the profiles) and regenerates ``transcript.md``. The JSONL is not touched.
    """
    if num_speakers is not None and num_speakers < 1:
        raise OpsError("the number of speakers must be at least 1")
    session_dir = Path(session_dir)
    segments = transcript.read_segments(session_dir)
    if not segments:
        raise OpsError("session has no segments")
    windows = SessionWindows.load(session_dir)
    emb = SessionEmbeddings.load(session_dir)
    if windows is not None and len(windows):
        points = windows.emb
        owners = _window_owners(segments, windows)
        embedded = [s for s in segments if owners.get(s.seq)]
    else:
        embedded = [s for s in segments if s.seq in emb]
        if not embedded:
            raise OpsError(
                "session has no speaker embeddings (recorded without speaker recognition?)"
            )
        points = np.vstack([emb[s.seq] for s in embedded])
        owners = {s.seq: [i] for i, s in enumerate(embedded)}
    if not embedded:
        raise OpsError("no transcript segment overlaps an embedded window")

    cluster_of = cluster_embeddings(
        points,
        num_speakers=num_speakers,
        max_speakers=cfg.refine_max_speakers,
        pval=cfg.refine_pval,
        min_pnum=cfg.refine_min_pnum,
        min_spectral=cfg.refine_min_spectral,
        ahc_threshold=cfg.refine_threshold,
        minor_size=cfg.refine_minor_windows if windows is not None and len(windows) else 0,
    )
    matcher = ProfileMatcher(store.list(), cfg.accept_threshold, cfg.margin)

    ids: dict[int, str] = {}  # cluster index -> speaker id
    profile_names: dict[str, str] = {}
    centroids: dict[int, np.ndarray] = {}
    next_n = 1
    for k in range(int(cluster_of.max()) + 1):  # numbered by first appearance
        centroids[k] = l2_normalize(points[cluster_of == k].mean(axis=0))
        match = matcher.match(centroids[k])
        if match.accepted and match.profile is not None:
            ids[k] = lab.PROFILE_PREFIX + match.profile.id
            profile_names[match.profile.id] = match.profile.name
        else:
            ids[k] = f"S{next_n}"
            next_n += 1

    entries: dict[int, dict] = {}
    for seg in embedded:
        idx = owners[seg.seq]
        votes: dict[int, int] = {}
        for i in idx:
            votes[int(cluster_of[i])] = votes.get(int(cluster_of[i]), 0) + 1
        # majority; ties go to the cluster whose centroid is closest to the segment's windows
        mean = l2_normalize(points[idx].mean(axis=0))
        k = max(votes, key=lambda c: (votes[c], float(centroids[c] @ mean)))
        entries[seg.seq] = {
            "speaker_id": ids[k],
            "conf": round(float(np.mean([points[i] @ centroids[k] for i in idx])), 3),
        }
    _fill_unembedded(segments, entries)

    session_labels = lab.SessionLabels(session_dir)
    session_labels.replace_clusters(
        [i for i in ids.values() if not i.startswith(lab.PROFILE_PREFIX)], profile_names
    )
    data = session_labels.load()
    for entry in entries.values():
        entry["name"] = lab.SessionLabels.display(data, entry["speaker_id"])
    lab.write_overlay(session_dir, entries, created=now_iso())
    markdown = lab.regenerate_markdown(session_dir)

    counts: dict[str, int] = {}
    for entry in entries.values():
        counts[entry["speaker_id"]] = counts.get(entry["speaker_id"], 0) + 1
    speakers = [(sid, lab.SessionLabels.display(data, sid), n) for sid, n in counts.items()]
    return RefineResult(len(segments), len(embedded), speakers, markdown)


def _window_owners(
    segments: list[transcript.Segment], windows: WindowSet
) -> dict[int, list[int]]:
    """seq -> indices of the windows (same stream) whose centre lies inside the segment.

    A segment shorter than the window spacing may contain no centre; it then takes the
    window overlapping it the most.
    """
    centers = (windows.t0 + windows.t1) / 2
    streams = np.array(windows.stream)
    out: dict[int, list[int]] = {}
    for seg in segments:
        same = streams == seg.source
        inside = np.flatnonzero(same & (centers >= seg.t_start) & (centers < seg.t_end))
        if len(inside):
            out[seg.seq] = [int(i) for i in inside]
            continue
        overlap = np.minimum(windows.t1, seg.t_end) - np.maximum(windows.t0, seg.t_start)
        overlap = np.where(same, overlap, -np.inf)
        best = int(np.argmax(overlap)) if len(overlap) else -1
        if best >= 0 and overlap[best] > 0:
            out[seg.seq] = [best]
    return out


def _fill_unembedded(segments: list[transcript.Segment], entries: dict[int, dict]) -> None:
    """Segments without an embedding (too short) take the neighbouring speaker of their stream."""
    by_source: dict[str, list[transcript.Segment]] = {}
    for seg in segments:
        by_source.setdefault(seg.source, []).append(seg)
    for segs in by_source.values():
        last: str | None = None
        for seg in segs:  # forward pass: previous labelled segment of the stream
            if seg.seq in entries:
                last = entries[seg.seq]["speaker_id"]
            elif last is not None:
                entries[seg.seq] = {"speaker_id": last, "conf": 0.0}
        nxt: str | None = None
        for seg in reversed(segs):  # leading segments: the next labelled one
            if seg.seq in entries:
                nxt = entries[seg.seq]["speaker_id"]
            elif nxt is not None:
                entries[seg.seq] = {"speaker_id": nxt, "conf": 0.0}
            else:
                entries[seg.seq] = {"speaker_id": lab.UNKNOWN_ID, "conf": 0.0}
