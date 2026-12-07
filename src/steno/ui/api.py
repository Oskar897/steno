"""The UI's JSON API as plain methods (no HTTP here, see ``steno.ui.server``).

Every handler returns a JSON-able dict or raises ``ApiError``. Nothing here blocks for
long: recording and jobs run on their own threads (``recorder``, ``jobs``).
"""

from __future__ import annotations

import logging
import re
import threading
import webbrowser
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from steno import (
    __version__,
    labels,
    llm,
    participants,
    profile_updates,
    projects,
    settings,
    transcript,
)
from steno.config import Config
from steno.language import LABELS as LANGUAGE_LABELS
from steno.language import MODES as LANGUAGE_MODES
from steno.language import LanguageTimeline, mode_of
from steno.profiles import ProfileError, ProfileStore
from steno.secure import SecureStorageError
from steno.ui.enroll import DEFAULT_SECONDS, Enroller, EnrollError
from steno.ui.events import EventBus
from steno.ui.jobs import JobBusy, JobManager, Progress, Runner
from steno.ui.recorder import EngineFactory, Recorder, RecorderError, segment_dict

log = logging.getLogger(__name__)

MAX_NAME_LEN = 80
MAX_SPEAKERS = 20
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PROFILE_ID_RE = re.compile(r"^[0-9a-f]{8}$")
_PROJECT_ID_RE = re.compile(r"^[0-9a-f]{12}$")
MAX_PATH_LEN = 1000
DOCS = {"summary": "summary.md", "todo": "todo.md"}
DOC_JOBS = ("summary", "todo", "auto")  # jobs that write summary.md / todo.md
AUTO_JOB = "auto"  # the jobs that run by themselves after a recording (Settings)
STEP_LABELS = {"finalize": "finalize", "clean": "clean-up", "title": "title",
               "summary": "summary", "todo": "to-do"}
QUIET_STEPS = {"title"}  # a failing automatic step that only gets a log line, no error
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class ApiError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


def clean_name(value: Any, what: str = "name") -> str:
    if not isinstance(value, str):
        raise ApiError(400, f"{what} must be text")
    text = _CONTROL_RE.sub(" ", value).strip()
    if not text:
        raise ApiError(400, f"{what} must not be empty")
    if len(text) > MAX_NAME_LEN:
        raise ApiError(400, f"{what} is longer than {MAX_NAME_LEN} characters")
    return text


def default_runners(cfg: Config, store_factory: Callable[[], ProfileStore]) -> dict[str, Runner]:
    """Finalize / clean-up / summary / to-do exactly as the CLI runs them."""

    def run_finalize(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
        from steno import finalize

        res = finalize.finalize_session(
            session_dir, cfg, store_factory(), num_speakers=params.get("speakers"),
            progress=progress)
        text = f"{res.segments} lines, {len(res.speakers)} speaker(s)"
        if len(res.speakers) == 1 and params.get("speakers") is None:
            text += " (only one found; set the number of speakers if you know it)"
        return text

    def run_clean(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
        from steno import clean

        res = clean.clean_session(session_dir, cfg.llm, progress=progress)
        return f"{clean.summary_line(res.meta)} ({res.meta['source']} text)"

    def cleaned_first(session_dir: Path, progress: Progress) -> str:
        """Summary and to-do read the cleaned text: clean up first when it is missing."""
        from steno import clean

        note = clean.ensure_clean(session_dir, cfg.llm, progress=progress)
        return f"; {note}" if note else ""

    def run_summary(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
        from steno import llm

        note = cleaned_first(session_dir, progress)
        progress("waiting for Claude", 0, 0)
        _, kind = llm.summarize(session_dir, cfg.llm)
        return f"summary saved ({kind} transcript){note}"

    def run_todo(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
        from steno import llm

        note = cleaned_first(session_dir, progress)
        progress("waiting for Claude", 0, 0)
        items, dropped, kind = llm.extract_todos(
            session_dir, cfg.llm, person=params.get("person"))
        return (f"{len(items)} to-do item(s) ({kind} transcript), {dropped} dropped "
                f"(no evidence, unsure or duplicate){note}")

    def run_title(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
        """Name an untitled meeting from its transcript; a title the user gave stays."""

        def untitled() -> bool:
            return projects.meeting_title(session_dir) == projects.DEFAULT_TITLE

        if not untitled():
            raise RuntimeError("the meeting already has a title")
        progress("waiting for Claude", 0, 0)
        title = llm.suggest_title(session_dir, cfg.llm)
        if not untitled():  # the user named it while Claude was thinking
            raise RuntimeError("the meeting was named meanwhile")
        meeting = projects.rename_meeting(session_dir, title)
        return f"titled: {meeting.title}"

    return {"finalize": run_finalize, "clean": run_clean, "title": run_title,
            "summary": run_summary, "todo": run_todo}


class UiApp:
    def __init__(
        self,
        cfg: Config,
        *,
        engine_factory: EngineFactory | None = None,
        runners: dict[str, Runner] | None = None,
        store_factory: Callable[[], ProfileStore] = ProfileStore,
        enroller_deps: dict[str, Any] | None = None,
        llm_probe: Callable[[], llm.ClaudeStatus] | None = None,
        llm_login: Callable[[Any], Any] | None = None,
        open_url: Callable[[str], Any] | None = None,
    ):
        self.cfg = cfg
        self.bus = EventBus()
        self._store_factory = store_factory
        self.recorder = Recorder(cfg, self.bus, engine_factory)
        # Is Claude Code installed and logged in? Asked with `claude auth status`, kept 60 s.
        self._llm = llm.StatusCache(llm_probe or (lambda: llm.probe_status(cfg.llm)))
        self._llm_login = llm_login or llm.start_login
        self._open_url = open_url or webbrowser.open
        self._login_proc: Any = None
        self._login_lock = threading.Lock()
        base = {kind: self._notice_auth(fn)
                for kind, fn in dict(runners or default_runners(cfg, store_factory)).items()}
        base[AUTO_JOB] = self._auto_runner(base)
        self.jobs = JobManager(self.bus, self._with_sync(base))
        self.recorder.on_stopped = self._after_recording
        self.enroller = Enroller(cfg, self.bus, store_factory=store_factory,
                                 is_recording=lambda: self.recorder.active, **(enroller_deps or {}))

    # -- helpers ------------------------------------------------------------------

    def _with_sync(self, runners: dict[str, Runner]) -> dict[str, Runner]:
        """After every job, copy its results into the meeting folder."""

        def wrap(kind: str, fn: Runner) -> Runner:
            def run(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
                result = fn(session_dir, params, progress)
                notes: list[str] = []
                try:
                    projects.sync(session_dir,
                                  recording=session_dir.name == self.recorder.active_session(),
                                  aside=kind in DOC_JOBS, notes=notes)
                    project = projects.project_of(session_dir)
                    if project is not None:
                        projects.write_index(project, self.recorder.active_session())
                except Exception:
                    log.exception("Could not update the meeting folder")
                self.bus.publish("projects", {"session": session_dir.name})
                return "; ".join([result, *notes])
            return run

        return {kind: wrap(kind, fn) for kind, fn in runners.items()}

    def _project(self, pid: str) -> projects.Project:
        if not _PROJECT_ID_RE.match(pid or ""):
            raise ApiError(404, "no such project")
        try:
            return projects.get_project(pid)
        except projects.ProjectError as exc:
            raise ApiError(404, str(exc)) from exc

    @staticmethod
    def _type(project: projects.Project | None, value: Any) -> str | None:
        """A meeting type name of ``project`` (checked), or None for no type."""
        if value in (None, ""):
            return None
        if project is None or not isinstance(value, str):
            raise ApiError(400, "a meeting type needs a project")
        try:
            t = project.find_type(value)
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        return t.name if t else None

    def _session_dir(self, session_id: str) -> Path:
        if not _SESSION_ID_RE.match(session_id):
            raise ApiError(404, "no such session")
        d = transcript.resolve_session(session_id)
        if d is None:
            raise ApiError(404, "no such session")
        return d

    def _finalize_needs_audio(self) -> bool:
        """The default finalize ([post] diarization "fast", asr_mode "refined") works from what
        the live run stored; only the thorough / re-transcribing modes read kept audio."""
        post = self.cfg.post
        return post.diarization == "thorough" or post.asr_mode in ("longform", "selective")

    def _notice_auth(self, fn: Runner) -> Runner:
        """A job that fails because Claude is not logged in: forget the cached status, so the
        page's indicator turns to "not logged in" at once."""

        def run(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
            try:
                return fn(session_dir, params, progress)
            except llm.LlmAuthError:
                self._llm.invalidate()
                self.bus.publish("llm", {})
                raise

        return run

    def _after_recording(self, session_id: str, keep_audio: bool,
                         auto_title: bool = False) -> None:
        s = settings.load()
        can_finalize = keep_audio or not self._finalize_needs_audio()
        steps = ["finalize"] if (s.auto_finalize or self.cfg.post.auto) and can_finalize else []
        if auto_title:  # the dock's per-meeting switch (it starts from the Settings value)
            steps.append("title")
        steps += [kind for kind, on in (("clean", s.auto_clean), ("summary", s.auto_summary),
                                        ("todo", s.auto_todo)) if on]
        steps = [k for k in steps if k in self.jobs.kinds]
        if not steps:
            return
        try:  # finalize as with `[post] auto = true`, then the switches from Settings
            self.jobs.submit(AUTO_JOB, session_id, self._session_dir(session_id),
                             {"steps": steps})
        except (JobBusy, ApiError) as exc:
            log.warning("automatic jobs after the recording skipped: %s", exc)

    def start_recovery(self) -> threading.Thread:
        """Recover interrupted meetings in the background (called once when the app starts)."""
        t = threading.Thread(target=self.recover_interrupted, name="ui-recover", daemon=True)
        t.start()
        return t

    def recover_interrupted(self) -> list[str]:
        """Meetings whose recording never stopped (the computer died, the app was killed): repair
        their audio and mark them finished (``steno.recover``), copy them into their meeting
        folders, then run the after-recording chain from Settings (finalize, clean-up, summary,
        to-do) for the latest one, as a normal Stop would have. Returns the session ids."""
        from steno import recover

        done: list[str] = []
        for d in recover.interrupted_sessions(active=self.recorder.active_session()):
            try:
                recover.recover_session(d)
            except Exception:
                log.exception("Could not recover the interrupted meeting %s", d.name)
                continue
            done.append(d.name)
            try:
                projects.sync(d, recording=False, docs=False)
            except Exception:
                log.exception("Could not update the meeting folder of %s", d.name)
        if not done:
            return done
        self.bus.publish("sessions", {})
        self.bus.publish("projects", {"session": done[-1]})
        latest = self._session_dir(done[-1])
        self._after_recording(done[-1], any(latest.glob("audio-*.flac")))
        return done

    @staticmethod
    def _auto_runner(base: dict[str, Runner]) -> Runner:
        """Run ``params["steps"]`` one after the other; a failing step does not stop the rest."""

        def run(session_dir: Path, params: dict[str, Any], progress: Progress) -> str:
            done, failed, skipped = [], [], []
            for step in params.get("steps", []):
                def step_progress(stage: str, d: int = 0, t: int = 0, _step=step) -> None:
                    progress(f"{STEP_LABELS.get(_step, _step)}: {stage}", d, t)

                step_progress("starting")
                try:
                    base[step](session_dir, {}, step_progress)
                    done.append(STEP_LABELS.get(step, step))
                except Exception as exc:
                    if step in QUIET_STEPS:  # e.g. the title: not logged in -> stays untitled
                        log.warning("automatic %s skipped: %s", step, exc)
                        skipped.append(f"{STEP_LABELS.get(step, step)} ({exc})")
                        continue
                    log.exception("automatic %s failed", step)
                    failed.append(f"{STEP_LABELS.get(step, step)} ({exc})")
            if failed and not done:
                raise RuntimeError("failed: " + "; ".join(failed))
            text = ("done: " + ", ".join(done) if done else "nothing to do") + (
                f"; failed: {'; '.join(failed)}" if failed else "")
            return text + (f"; skipped: {'; '.join(skipped)}" if skipped else "")

        return run

    @staticmethod
    def _store_call(fn: Callable[[], Any]) -> Any:
        try:
            return fn()
        except ProfileError as exc:
            raise ApiError(400, str(exc)) from exc
        except SecureStorageError as exc:
            raise ApiError(500, f"voice profile storage: {exc}") from exc

    # -- status -------------------------------------------------------------------

    def status(self) -> dict[str, Any]:
        job = self.jobs.running()
        return {
            "version": __version__,
            "recorder": self.recorder.snapshot(),
            "job": job.as_dict() if job else None,
            "jobs": self.jobs.list()[:5],
            "config": {
                "capture_mic": self.cfg.audio.capture_mic,
                "capture_loopback": self.cfg.audio.capture_loopback,
                "asr_model": self.cfg.asr.model,
                "llm_model": self.cfg.llm.model,
                "llm_language": self.cfg.llm.language,
                "post_auto": self.cfg.post.auto,
                "speakers_enabled": self.cfg.speakers.enabled,
                "languages": [{"id": m, "label": LANGUAGE_LABELS[m]} for m in LANGUAGE_MODES],
                "default_language": mode_of(self.cfg.asr.language) or "sv",
            },
        }

    # -- recording ----------------------------------------------------------------

    def record_start(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.enroller.active:
            raise ApiError(409, "a voice recording for a person is running; wait for it to finish")
        cfg = self.cfg.audio
        mic = body.get("mic", cfg.capture_mic)
        loopback = body.get("loopback", cfg.capture_loopback)
        keep = body.get("keep_audio", False)
        auto_title = body.get("auto_title", settings.load().auto_title)
        if not all(isinstance(v, bool) for v in (mic, loopback, keep, auto_title)):
            raise ApiError(400, "mic, loopback, keep_audio and auto_title must be true or false")
        language = self._language(body.get("language"), allow_none=True)
        pid = body.get("project")
        project = self._project(pid) if pid and pid != "inbox" else None
        title = body.get("title")
        title = clean_name(title, "title") if isinstance(title, str) and title.strip() else None
        mtype = self._type(project, body.get("type"))
        folder = body.get("folder")
        if folder is not None:  # record into an existing meeting folder of the project
            if project is None or not isinstance(folder, str) or not folder.strip():
                raise ApiError(400, "folder needs a project")
            try:
                kind, own_title, path = projects.check_existing_folder(project, folder)
            except projects.ProjectError as exc:
                raise ApiError(400, str(exc)) from exc
            mtype, folder = (kind.name if kind else None), str(path)
            title = title or own_title  # named after the folder: never auto-titled
        people = self._participants_from(body)
        try:
            self.recorder.start(keep_audio=keep, mic=mic, loopback=loopback, project=project,
                                title=title, mtype=mtype, auto_title=auto_title,
                                folder=folder, participants=people, language=language)
        except RecorderError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"recorder": self.recorder.snapshot()}

    @staticmethod
    def _language(value: Any, *, allow_none: bool = False) -> str | None:
        if value is None and allow_none:
            return None
        if not isinstance(value, str) or value not in LANGUAGE_MODES:
            raise ApiError(400, "language must be one of: " + ", ".join(LANGUAGE_MODES))
        return value

    def record_language(self, body: dict[str, Any]) -> dict[str, Any]:
        """Change the language of the meeting being recorded (``sv``, ``en`` or ``auto``)."""
        language = self._language(body.get("language"))
        try:
            self.recorder.set_language(language)
        except RecorderError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"recorder": self.recorder.snapshot()}

    def _participants_from(self, body: dict[str, Any]) -> participants.Participants | None:
        """``participants`` (profile ids that exist), ``guests`` (names of people without a voice
        profile), ``speakers`` and ``sources`` (one person per audio stream, as for the
        participants API) of a record/start body."""
        ids = body.get("participants")
        count = body.get("speakers")
        guests = body.get("guests")
        sources = body.get("sources")
        if ids is None and count is None and guests is None and sources is None:
            return None
        ids = self._id_list(ids, "participants") if ids is not None else []
        count = self._speaker_count(count) if count is not None else None
        names = self._guest_list(guests) if guests is not None else []
        self._known_people(ids)
        pins = self._start_pins(sources) if sources is not None else {}
        for to in pins.values():  # the pinned person is in the meeting too
            pid = to.get("profile_id")
            if pid and pid not in ids:
                ids.append(pid)
            elif not pid and not any(participants.same_name(g, to["name"]) for g in names):
                names.append(to["name"])
        return participants.Participants(tuple(ids), count, tuple(names),
                                         sources=tuple(pins.items()))

    def _start_pins(self, value: Any) -> dict[str, dict[str, Any]]:
        if not isinstance(value, dict):
            raise ApiError(400, "sources must be an object: source -> person")
        out: dict[str, dict[str, Any]] = {}
        for src, who in value.items():
            if src not in ("mic", "loopback"):
                raise ApiError(400, f"no such audio source: {src}")
            if who is None:
                continue
            if not isinstance(who, dict):
                raise ApiError(400, "a source's person is {profile: id} or {name: name}")
            out[src] = self._reassign_target(who)
        return out

    def _guest_name(self, value: Any) -> str:
        """A guest's name, cleaned; 400 when it is not usable or already belongs to a person in
        People (that person is added from the list instead)."""
        name = participants.clean_guest(value)
        if name is None:
            raise ApiError(400, f"a guest's name is 1-{participants.MAX_GUEST_LEN} letters, "
                                "digits or spaces")
        found = self._store_call(lambda: self._store_factory().find_by_name(name))
        if found is not None:
            raise ApiError(400, f"{found.name} is already in People: add them from the list")
        return name

    def _guest_list(self, value: Any) -> list[str]:
        if not isinstance(value, list) or len(value) > participants.MAX_GUESTS:
            raise ApiError(400, "guests must be a list of names")
        names: dict[str, str] = {}
        for item in value:
            name = self._guest_name(item)
            names.setdefault(name.casefold(), name)
        return list(names.values())

    @staticmethod
    def _id_list(value: Any, what: str) -> list[str]:
        if (not isinstance(value, list) or len(value) > participants.MAX_PROFILES
                or not all(isinstance(i, str) for i in value)):
            raise ApiError(400, f"{what} must be a list of person ids")
        return list(dict.fromkeys(value))

    @staticmethod
    def _speaker_count(value: Any) -> int:
        if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= MAX_SPEAKERS:
            raise ApiError(400, f"speakers must be a whole number 1-{MAX_SPEAKERS}")
        return value

    def record_pause(self) -> dict[str, Any]:
        try:
            self.recorder.pause()
        except RecorderError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"recorder": self.recorder.snapshot()}

    def record_resume(self) -> dict[str, Any]:
        try:
            self.recorder.resume()
        except RecorderError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"recorder": self.recorder.snapshot()}

    def record_auto_title(self, body: dict[str, Any]) -> dict[str, Any]:
        """Switch the automatic title for the meeting being recorded."""
        enabled = body.get("enabled")
        if not isinstance(enabled, bool):
            raise ApiError(400, "enabled must be true or false")
        try:
            self.recorder.set_auto_title(enabled)
        except RecorderError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"recorder": self.recorder.snapshot()}

    # -- Claude Code (AI features) -------------------------------------------------

    def llm_status(self, refresh: bool = False) -> dict[str, Any]:
        """Is Claude Code installed and logged in? (``claude auth status``, cached 60 s)"""
        status = self._llm.get(refresh=refresh)
        with self._login_lock:
            waiting = self._login_proc is not None and self._login_proc.poll() is None
        return {"llm": {**status.as_dict(), "login_running": waiting}}

    def llm_login(self) -> dict[str, Any]:
        """Open ``claude auth login`` in a console window; the user finishes it in the browser."""
        with self._login_lock:
            if self._login_proc is not None and self._login_proc.poll() is None:
                return {"started": False, "running": True}
            try:
                proc = self._llm_login(self.cfg.llm)
            except llm.LlmError as exc:
                raise ApiError(409, str(exc)) from exc
            self._login_proc = proc
        threading.Thread(target=self._after_login, args=(proc,), name="claude-login",
                         daemon=True).start()
        return {"started": True, "running": True}

    def _after_login(self, proc: Any) -> None:
        try:
            proc.wait()
        except Exception:
            log.debug("could not wait for the login console", exc_info=True)
            return
        self._llm.invalidate()
        self.bus.publish("llm", {})

    def llm_install_page(self) -> dict[str, Any]:
        """Open the Claude Code install page in the default browser (a fixed address)."""
        try:
            self._open_url(llm.INSTALL_URL)
        except Exception as exc:
            raise ApiError(500, f"could not open the browser: {exc}") from exc
        return {"ok": True}

    # -- settings -----------------------------------------------------------------

    def settings_get(self) -> dict[str, Any]:
        return {"settings": asdict(settings.load())}

    def settings_set(self, body: dict[str, Any]) -> dict[str, Any]:
        if "glossary" in body and not isinstance(body["glossary"], list | str):
            raise ApiError(400, "glossary must be a list of words")
        for key in ("auto_finalize", "auto_title", "auto_clean", "auto_summary", "auto_todo",
                    "transparent", "mini_strip", "onboarded", "show_live_text"):
            if key in body and not isinstance(body[key], bool):
                raise ApiError(400, f"{key} must be true or false")
        if "theme" in body and body["theme"] not in settings.THEMES:
            raise ApiError(400, "theme must be system, dark or light")
        scale = body.get("ui_scale", 100)
        if type(scale) is not int or scale not in settings.UI_SCALES:
            allowed = ", ".join(map(str, settings.UI_SCALES))
            raise ApiError(400, f"ui_scale must be one of: {allowed}")
        if "intensity" in body and body["intensity"] not in settings.INTENSITIES:
            raise ApiError(400, "intensity must be subtle, medium or strong")
        if "title_language" in body and body["title_language"] not in settings.TITLE_LANGUAGES:
            raise ApiError(400, "title_language must be en or sv")
        if "palette" in body and body["palette"] not in settings.PALETTES:
            raise ApiError(400, "palette must be one of: " + ", ".join(settings.PALETTES))
        s = settings.update(body)
        self.bus.publish("settings", asdict(s))
        return {"settings": asdict(s)}

    # -- projects -----------------------------------------------------------------

    def projects_list(self) -> dict[str, Any]:
        out = [_project_info(p) for p in projects.list_projects()]
        inbox = [s for s in projects.inbox_sessions() if not projects.is_archived(s.dir)]
        return {"projects": out, "inbox": len(inbox)}

    def project_add(self, body: dict[str, Any]) -> dict[str, Any]:
        """A new project: ``{"name", "folder"?}`` (a label, optionally linked to a folder).
        Older form: ``{"path", "create"?, "name"?}`` registers a folder as a project."""
        path = body.get("path")
        try:
            if path is None:
                name = clean_name(body.get("name"), "name")
                folder = _opt_path(body.get("folder"))
                p = projects.create_project(name, folder)
            else:
                if not isinstance(path, str) or not path.strip() or len(path) > MAX_PATH_LEN:
                    raise ApiError(400, "path must be a folder path")
                name = body.get("name")
                if name is not None:
                    name = clean_name(name, "name")
                p = projects.add_project(path.strip(), name=name,
                                         create=bool(body.get("create")))
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        except OSError as exc:
            raise ApiError(400, f"cannot use that folder: {exc}") from exc
        self.bus.publish("projects", {})
        return {"project": _project_info(p)}

    def project_update(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Rename, link or unlink a folder, archive or restore: ``{"name"?, "folder"?
        (a path, or null to unlink), "archived"?}``."""
        self._project(pid)
        archived = body.get("archived")
        if archived is not None and not isinstance(archived, bool):
            raise ApiError(400, "archived must be true or false")
        try:
            if "name" in body:
                projects.rename_project(pid, clean_name(body.get("name"), "name"))
            if "folder" in body:
                projects.set_project_folder(pid, _opt_path(body.get("folder")))
            if archived is not None:
                projects.set_project_archived(pid, archived)
            p = projects.get_project(pid)
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        except OSError as exc:
            raise ApiError(409, f"cannot write the project: {exc}") from exc
        self.bus.publish("projects", {})
        return {"project": _project_info(p)}

    def _subfolder_call(self, fn: Callable[[], projects.Project]) -> dict[str, Any]:
        try:
            p = fn()
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        except OSError as exc:
            raise ApiError(409, f"cannot use that folder: {exc}") from exc
        self.bus.publish("projects", {})
        return {"project": _project_info(p)}

    def subfolder_add(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """``{"folder", "name"?, "create"?}``: an existing folder anywhere (named after it
        unless ``name``), or with ``create`` a new folder ``name`` made inside ``folder``."""
        self._project(pid)
        folder = _opt_path(body.get("folder"))
        if folder is None:
            raise ApiError(400, "pick a folder")
        create = body.get("create", False)
        if not isinstance(create, bool):
            raise ApiError(400, "create must be true or false")
        name = body.get("name")
        name = clean_name(name, "name") if isinstance(name, str) and name.strip() else None
        if create and name is None:
            raise ApiError(400, "give the new folder a name")
        return self._subfolder_call(lambda: projects.add_type(pid, name, folder, create=create))

    def subfolder_rename(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        project = self._project(pid)
        old = self._type(project, body.get("name"))
        if old is None:
            raise ApiError(400, "name must be the subfolder's name")
        new = clean_name(body.get("new_name"), "new_name")
        return self._subfolder_call(lambda: projects.rename_type(pid, old, new))

    def subfolder_folder(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Change folder: point a subfolder at another existing folder."""
        project = self._project(pid)
        name = self._type(project, body.get("name"))
        folder = _opt_path(body.get("folder"))
        if name is None or folder is None:
            raise ApiError(400, "give the subfolder's name and a folder")
        return self._subfolder_call(lambda: projects.set_type_folder(pid, name, folder))

    def project_types(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Replace the meeting types: ``{"types": [{"name", "folder"}]}``."""
        self._project(pid)
        types = body.get("types")
        if not isinstance(types, list):
            raise ApiError(400, "types must be a list of {name, folder}")
        try:
            p = projects.set_types(pid, types)
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        except OSError as exc:
            raise ApiError(409, f"cannot write the project: {exc}") from exc
        self.bus.publish("projects", {})
        return {"types": _types(p)}

    def project_remove(self, pid: str) -> dict[str, Any]:
        self._project(pid)
        projects.remove_project(pid)
        self.bus.publish("projects", {})
        return {"ok": True}

    def inbox_delete(self) -> dict[str, Any]:
        """Delete every meeting in the inbox that the app shows (not the archived ones)."""
        sessions = [s for s in projects.inbox_sessions() if not projects.is_archived(s.dir)]
        self._check_not_busy({s.dir.name for s in sessions})
        count = 0
        for s in sessions:
            try:
                projects.delete_meeting(s.dir)
                count += 1
            except OSError:
                log.exception("Could not delete %s", s.dir.name)
        self.bus.publish("projects", {})
        self.bus.publish("sessions", {})
        return {"ok": True, "deleted": count}

    def project_check_folder(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Can the next recording go into this existing meeting folder? (dock button)"""
        project = self._project(pid)
        folder = body.get("folder")
        if not isinstance(folder, str) or not folder.strip():
            raise ApiError(400, "folder must be a path")
        try:
            kind, title, path = projects.check_existing_folder(project, folder)
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        return {"folder": str(path), "name": path.name, "type": kind.name if kind else "",
                "title": title}

    def _check_not_busy(self, sessions: set[str]) -> None:
        if self.recorder.active_session() in sessions:
            raise ApiError(409, "stop the recording first: it is one of these meetings")
        job = self.jobs.running()
        if job is not None and job.session in sessions:
            raise ApiError(409, "wait for the running job on one of these meetings to finish")

    def project_delete(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Remove a project; ``meetings``: also delete all its meetings (own files stay)."""
        project = self._project(pid)
        meetings = body.get("meetings", False)
        if not isinstance(meetings, bool):
            raise ApiError(400, "meetings must be true or false")
        if meetings:
            self._check_not_busy({m.session for m in projects.all_meetings(project)})
        try:
            count = projects.delete_project(pid, meetings=meetings)
        except (projects.ProjectError, OSError) as exc:
            raise ApiError(409, f"cannot delete the project: {exc}") from exc
        self.bus.publish("projects", {})
        self.bus.publish("sessions", {})
        return {"ok": True, "deleted": count}

    def type_delete(self, pid: str, body: dict[str, Any]) -> dict[str, Any]:
        """Remove a subfolder from Steno; ``meetings`` (default true): also delete its
        meetings, else they stay in the project (kept in Steno). Folders always stay."""
        project = self._project(pid)
        name = body.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ApiError(400, "name must be the subfolder's name")
        meetings = body.get("meetings", True)
        if not isinstance(meetings, bool):
            raise ApiError(400, "meetings must be true or false")
        try:
            kind = project.find_type(name)
        except projects.ProjectError as exc:
            raise ApiError(404, str(exc)) from exc
        if kind is None:
            raise ApiError(404, "no such subfolder")
        self._check_not_busy({m.session for m in projects.type_meetings(project, kind)})
        try:
            count = projects.delete_type(pid, kind.name, meetings=meetings)
        except (projects.ProjectError, OSError) as exc:
            raise ApiError(409, f"cannot delete the subfolder: {exc}") from exc
        self.bus.publish("projects", {})
        self.bus.publish("sessions", {})
        return {"ok": True, "deleted": count}

    def project_meetings(self, pid: str) -> dict[str, Any]:
        live = self.recorder.active_session()
        if pid == "inbox":
            items = [(s.dir, projects.meeting_title(s.dir), "", None)
                     for s in projects.inbox_sessions()]
        else:
            project = self._project(pid)
            dirs = {projects._key(project.type_dir(t)): t.name for t in project.types}
            items = []
            for m in projects.list_meetings(project):
                d = transcript.resolve_session(m.session)
                if d is not None:
                    mtype = dirs.get(projects._key(m.folder.parent)) if m.folder else None
                    items.append((d, m.title, str(m.folder or ""), mtype))
        out = []
        for d, title, folder, mtype in items:
            info = transcript.load_session_info(d)
            out.append({
                "session": info.id, "title": title, "folder": folder, "type": mtype,
                "started_at": info.started_at, "ended_at": info.ended_at,
                "recording": info.id == live, "segments": info.segments,
                "has_summary": (d / "summary.md").is_file(),
                "has_todo": (d / "todo.md").is_file(),
                "has_clean": (d / "clean.jsonl").is_file(),
                "archived": projects.is_archived(d),
            })
        return {"meetings": out}

    def meeting_rename(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        d = self._session_dir(session_id)
        title = clean_name(body.get("title"), "title")
        try:
            m = projects.rename_meeting(d, title)
        except OSError as exc:
            raise ApiError(409, f"cannot rename the meeting folder: {exc}") from exc
        self.bus.publish("projects", {"session": session_id})
        return {"title": m.title, "folder": str(m.folder or "")}

    def meeting_move(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        d = self._session_dir(session_id)
        if session_id == self.recorder.active_session():
            raise ApiError(409, "stop the recording before moving it")
        if body.get("project") == "inbox":  # back to the inbox: no folder in any project
            if body.get("type") not in (None, ""):
                raise ApiError(400, "the inbox has no meeting types")
            try:
                m = projects.move_to_inbox(d)
            except OSError as exc:
                raise ApiError(409, f"cannot move the meeting folder: {exc}") from exc
            self.bus.publish("projects", {"session": session_id})
            return {"title": m.title, "folder": "", "project": "inbox", "type": None}
        project = self._project(str(body.get("project") or ""))
        mtype = self._type(project, body.get("type"))
        try:
            m = projects.move_meeting(d, project, mtype)
        except projects.ProjectError as exc:
            raise ApiError(409, str(exc)) from exc
        except OSError as exc:
            raise ApiError(409, f"cannot move the meeting folder: {exc}") from exc
        self.bus.publish("projects", {"session": session_id})
        return {"title": m.title, "folder": str(m.folder or ""), "project": project.id,
                "type": mtype}

    def meeting_save(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Save to an existing folder (the user's meeting folder inside a subfolder of any
        project): transcript, summary and to-do are written there."""
        d = self._session_dir(session_id)
        if session_id == self.recorder.active_session():
            raise ApiError(409, "stop the recording first")
        folder = _opt_path(body.get("folder"))
        if folder is None:
            raise ApiError(400, "pick a folder")
        try:
            project, m = projects.save_to_folder(d, folder)
        except projects.ProjectError as exc:
            raise ApiError(400, str(exc)) from exc
        except OSError as exc:
            raise ApiError(409, f"cannot write the meeting folder: {exc}") from exc
        self.bus.publish("projects", {"session": session_id})
        return {"title": m.title, "folder": str(m.folder), "project": project.id,
                "type": projects.type_of(d)}

    def meeting_archive(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        d = self._session_dir(session_id)
        archived = body.get("archived", True)
        if not isinstance(archived, bool):
            raise ApiError(400, "archived must be true or false")
        if archived and session_id == self.recorder.active_session():
            raise ApiError(409, "stop the recording before archiving it")
        projects.set_archived(d, archived)
        self.bus.publish("projects", {"session": session_id})
        return {"archived": archived}

    def meeting_delete(self, session_id: str) -> dict[str, Any]:
        d = self._session_dir(session_id)
        if session_id == self.recorder.active_session():
            raise ApiError(409, "stop the recording before deleting it")
        job = self.jobs.running()
        if job is not None and job.session == session_id:
            raise ApiError(409, "wait for the running job on this meeting to finish")
        try:
            projects.delete_meeting(d)
        except OSError as exc:
            raise ApiError(409, f"cannot delete the meeting: {exc}") from exc
        self.bus.publish("projects", {"session": session_id})
        self.bus.publish("sessions", {"session": session_id})
        return {"ok": True}

    def session_doc(self, session_id: str, kind: str) -> dict[str, Any]:
        d = self._session_dir(session_id)
        if kind not in DOCS:
            raise ApiError(404, "no such document")
        text = _read_text(d / DOCS[kind])
        if text is None:
            raise ApiError(404, f"this meeting has no {kind} yet")
        return {"markdown": text}

    def record_stop(self) -> dict[str, Any]:
        try:
            self.recorder.stop()
        except RecorderError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"recorder": self.recorder.snapshot()}

    # -- sessions -----------------------------------------------------------------

    def sessions(self) -> dict[str, Any]:
        live = self.recorder.active_session()
        out = []
        for info in reversed(transcript.list_sessions()):
            d = info.dir
            out.append({
                "id": info.id,
                "started_at": info.started_at,
                "ended_at": info.ended_at,
                "segments": info.segments,
                "sources": info.sources,
                "recording": info.id == live,
                "has_final": (d / "final.jsonl").is_file(),
                "has_clean": (d / "clean.jsonl").is_file(),
                "has_summary": (d / "summary.md").is_file(),
                "has_todo": (d / "todo.md").is_file(),
                "has_audio": any(d.glob("audio-*.flac")),
            })
        return {"sessions": out}

    def session(self, session_id: str, view: str | None = None) -> dict[str, Any]:
        from steno import clean, finalize, llm

        d = self._session_dir(session_id)
        info = transcript.load_session_info(d)
        has_final = finalize.has_final(d)
        if view not in (None, "live", "final"):
            raise ApiError(400, "view must be live or final")
        use_final = has_final and view != "live"
        if view == "final" and not has_final:
            raise ApiError(404, "this session has no final transcript")
        if use_final:
            segments = finalize.read_final_resolved(d)  # with the user's corrections
            kind = "final"
        else:
            segments = labels.resolve_segments(d, transcript.read_best(d))
            kind = "live"
        if view is None:  # the cleaned text while it still matches what it was made from
            cleaned = clean.clean_overlay(d, segments) if segments else None
            if cleaned is not None:
                segments, kind = cleaned, "clean"
        clean_info = clean.status(d)
        project = projects.project_of(d)
        # while recording: lines the refine pass went through although their text stayed
        refined = self.recorder.refined_seqs() if info.id == self.recorder.active_session() else ()
        return {
            "id": info.id,
            "title": projects.meeting_title(d),
            "project": project.id if project is not None else None,
            "type": projects.type_of(d),
            "folder": str(projects.meeting_folder(d) or ""),
            "started_at": info.started_at,
            "ended_at": info.ended_at,
            "model": info.model,
            "language": _language_info(d),
            "sources": info.sources,
            "recording": info.id == self.recorder.active_session(),
            "has_final": has_final,
            "has_audio": any(d.glob("audio-*.flac")),
            "view": kind,
            "segments": [segment_dict(s, refined=s.rev is not None or s.seq in refined)
                         for s in segments],
            # which labels the lines carry: "final" (finalize) or "live"; clean text keeps
            # the labels of the text it was made from
            "speaker_space": "final" if use_final else "live",
            "speakers": self._speakers(d, segments, "final" if use_final else "live"),
            "participants": participants.read(d).to_json(),
            "profile_updates": profile_updates.summary(d),
            "summary": _read_text(d / llm.SUMMARY_NAME),
            "todo": _read_text(d / llm.TODO_MD_NAME),
            # which text the clean-up sends, and which one summary / to-do would send (text only)
            "clean_source": "final" if has_final else "live",
            "clean": clean_info,
            "llm_source": "clean" if clean_info and clean_info["fresh"] else (
                "final" if has_final else "live"),
        }

    @staticmethod
    def _speakers(d: Path, segments: list, kind: str) -> list[dict[str, Any]]:
        data = labels.SessionLabels(d).load()
        agg: dict[str, dict[str, Any]] = {}
        for s in segments:
            key = s.speaker_id or f"name:{s.speaker}"
            e = agg.get(key)
            if e is None:
                e = agg[key] = {
                    "id": s.speaker_id, "name": s.speaker, "segments": 0, "seconds": 0.0,
                    "provisional": False,
                }
            e["segments"] += 1
            e["seconds"] = round(e["seconds"] + max(0.0, s.t_end - s.t_start), 1)
            e["provisional"] = bool(s.provisional)  # state of the latest line
        out = []
        for e in agg.values():
            sid = e["id"]
            is_cluster = sid is not None and labels.cluster_number(sid) is not None
            named = bool(data["clusters"].get(sid, {}).get("name")) if is_cluster else True
            if kind == "final":  # final labels are a new namespace: naming happens on live lines
                named = not (is_cluster and e["name"] == f"Speaker {labels.cluster_number(sid)}")
            # final speakers can be named too (the name goes to the overlapping live cluster
            # and finalize runs again, see ops.name_final_speaker)
            e["can_name"] = is_cluster and (kind == "live" or not named)
            e["named"] = named
            e["can_reassign"] = True  # anyone can be corrected ("Who is this?")
            out.append(e)
        out.sort(key=lambda e: -e["seconds"])
        return out

    # -- participants ---------------------------------------------------------------

    def participants_get(self, session_id: str) -> dict[str, Any]:
        d = self._session_dir(session_id)
        return {"participants": participants.read(d).to_json()}

    def _known_people(self, ids: list[str]) -> None:
        """400 unless every id is a person that exists."""
        if not ids:
            return
        known = {p.id for p in self._store_call(lambda: self._store_factory().list())}
        for pid in ids:
            if not _PROFILE_ID_RE.match(pid) or pid not in known:
                raise ApiError(400, f"no such person: {pid}")

    def participants_set(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """Replace the lists (``profiles``, ``guests``), add or remove one person (``add``,
        ``remove``: a person id) or guest (``add_guest``, ``remove_guest``: a name) and/or set
        the expected number of speakers, and/or say who the one person in an audio stream is
        (``sources``: ``{"loopback": {"profile": id} | {"name": name} | null}``, null: anybody
        again); also while recording (live matching re-reads the file every few seconds)."""
        d = self._session_dir(session_id)
        add, remove, profiles = body.get("add"), body.get("remove"), body.get("profiles")
        guests = self._guest_list(body["guests"]) if body.get("guests") is not None else None
        add_guest = self._guest_name(body["add_guest"]) if body.get("add_guest") is not None \
            else None
        remove_guest = body.get("remove_guest")
        if remove_guest is not None and not isinstance(remove_guest, str):
            raise ApiError(400, "remove_guest must be a name")
        for value in (add, remove):
            if value is not None and (not isinstance(value, str)
                                      or not _PROFILE_ID_RE.match(value)):
                raise ApiError(400, "add and remove must be a person id")
        if profiles is not None:
            profiles = self._id_list(profiles, "profiles")
        self._known_people(([add] if add else []) + (profiles or []))
        count, clear = None, False
        if "count" in body:
            if body["count"] is None:
                clear = True
            else:
                count = self._speaker_count(body["count"])
        pins = self._source_pins(d, body["sources"]) if body.get("sources") is not None else None
        if (add is None and remove is None and profiles is None and count is None and not clear
                and guests is None and add_guest is None and remove_guest is None and not pins):
            raise ApiError(400, "nothing to change: send profiles, guests, add, remove, "
                                "add_guest, remove_guest, count or sources")
        if ((add is not None or add_guest is not None) and profiles is None and guests is None
                and not participants.read(d).restricts):
            # The list was "everybody". Starting one narrows recognition to it, so the people
            # already recognised in this meeting go in too (or they would stop being matched).
            profiles = self._recognised_people(d)
        current = participants.update(d, profiles=profiles, add=add, remove=remove, count=count,
                                      clear_count=clear, guests=guests, add_guest=add_guest,
                                      remove_guest=remove_guest, sources=pins)
        if pins:
            for to in pins.values():
                if to is not None:
                    self._reassign_people(d, to)
            current = participants.read(d)
            self._relabelled(d, session_id)
        self.bus.publish("participants", {"session": session_id})
        return {"participants": current.to_json()}

    def _source_pins(self, d: Path, value: Any) -> dict[str, dict[str, Any] | None]:
        """``sources`` of a participants body, checked: streams of this meeting only, each one a
        person (as in "Who is this?") or None."""
        if not isinstance(value, dict) or not value:
            raise ApiError(400, "sources must be an object: source -> person or null")
        known = set(transcript.load_session_info(d).sources or ()) | {"mic", "loopback"}
        out: dict[str, dict[str, Any] | None] = {}
        for src, who in value.items():
            if src not in known:
                raise ApiError(400, f"no such audio source: {src}")
            if who is None:
                out[src] = None
            elif isinstance(who, dict):
                out[src] = self._reassign_target(who)
            else:
                raise ApiError(400, "a source's person is {profile: id} or {name: name}")
        return out

    def _relabelled(self, d: Path, session_id: str) -> None:
        """Lines changed speaker without a new transcript (one-person streams): refresh the
        offered voices (after the meeting) and the Markdown files, tell the page."""
        from steno import ops

        recording = session_id == self.recorder.active_session()
        if not recording:
            try:
                ops.clean_pending(d)
                if self.cfg.profiles.update != "off":
                    self._store_call(lambda: ops.sync_reassigned_voices(
                        d, self.cfg.profiles.auto_update_min_s))
            except Exception:  # the voice is optional: the labels changed anyway
                log.exception("Could not refresh the offered voices of %s", session_id)
        try:
            ops.regenerate_markdown_files(d)
            projects.sync(d, recording=recording, docs=False)
        except Exception:
            log.exception("Could not update the transcript files of %s", session_id)
        self.bus.publish("names", {"session": session_id})

    def _recognised_people(self, d: Path) -> list[str]:
        """Ids of the enrolled people the meeting's lines (live and final) already show."""
        from steno import finalize

        ids: set[str] = set()
        segments = labels.resolve_segments(d, transcript.read_best(d))
        if (d / finalize.FINAL_NAME).is_file():
            segments = segments + finalize.read_final_resolved(d)
        for seg in segments:
            if seg.speaker_id and seg.speaker_id.startswith(labels.PROFILE_PREFIX):
                ids.add(seg.speaker_id[len(labels.PROFILE_PREFIX):])
        for entry in labels.SessionLabels(d).load()["clusters"].values():
            if entry.get("profile_id"):
                ids.add(str(entry["profile_id"]))
        if not ids:
            return []
        known = {p.id for p in self._store_call(lambda: self._store_factory().list())}
        return sorted(ids & known)

    # -- voice profile updates after the meeting -------------------------------------

    def profile_updates_get(self, session_id: str) -> dict[str, Any]:
        """The people this meeting could teach the voice profiles (see ``steno.profile_updates``):
        ``[{id, name, samples, seconds}]``, no biometric data. Not while recording."""
        d = self._session_dir(session_id)
        if session_id == self.recorder.active_session():
            return {"updates": []}
        return {"updates": self._store_call(
            lambda: profile_updates.prune(d, self._store_factory()))}

    def profile_updates_set(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """``{"apply": [ids] | "all", "skip": [ids] | "all"}``: add the pending samples of the
        ``apply`` people to their profiles and discard those of the ``skip`` people. Whatever
        is not mentioned stays pending. A guest (``guest`` in the listing) becomes a new person
        (or extends the person of that name): the guest moves from the meeting's guest list to
        its people and the speaker named after them is tied to the new profile."""
        d = self._session_dir(session_id)
        if session_id == self.recorder.active_session():
            raise ApiError(409, "the meeting is still being recorded")
        pending = [r["id"] for r in profile_updates.summary(d)]
        chosen: dict[str, list[str]] = {}
        for key in ("apply", "skip"):
            value = body.get(key)
            if value is None:
                chosen[key] = []
            elif value == "all":
                chosen[key] = pending
            else:
                chosen[key] = self._id_list(value, key)
        if not body.get("apply") and not body.get("skip"):
            raise ApiError(400, "nothing to do: send apply or skip (a list of person ids or all)")
        if set(chosen["apply"]) & set(chosen["skip"]):
            raise ApiError(400, "a person cannot be both applied and skipped")
        rows = {r["id"]: r for r in profile_updates.summary(d)}
        for pid in chosen["apply"]:
            if rows.get(pid, {}).get("reason"):
                raise ApiError(400, f"{rows[pid]['name']}: {rows[pid]['reason']}")
        created: dict[str, Any] = {}
        added = self._store_call(lambda: profile_updates.resolve(
            d, self._store_factory(), apply=chosen["apply"], skip=chosen["skip"],
            created=created))
        for gid, profile in created.items():
            self._guest_became_person(d, rows[gid]["name"], profile)
        if added:
            self.bus.publish("names", {"session": session_id})
        return {"applied": added,
                "updates": self._store_call(
                    lambda: profile_updates.prune(d, self._store_factory()))}

    def _guest_became_person(self, session_dir: Path, name: str, profile: Any) -> None:
        """A guest now has a voice profile: the person replaces the guest in the meeting's lists
        and the speaker that was named after the guest is tied to the profile."""
        from steno import ops

        for cluster in ops.named_guest_clusters(session_dir, [name]).values():
            labels.SessionLabels(session_dir).set_cluster_name(cluster, profile.name, profile.id)
        labels.bind_reassigned_name(session_dir, name, profile.id, profile.name)
        participants.update(session_dir, add=profile.id, remove_guest=name)
        labels.regenerate_markdown(session_dir)
        self.bus.publish("participants", {"session": session_dir.name})

    def _note_participant(self, session_dir: Path, profile_id: str | None,
                          name: str | None = None) -> None:
        """A speaker was named as a person: join the meeting's list when it has one (an empty
        list means everybody, so adding one person would wrongly narrow it). A guest of that
        name is the person now: the guest entry and its pending voice go."""
        if not profile_id or not participants.read(session_dir).restricts:
            return
        participants.update(session_dir, add=profile_id, remove_guest=name)
        if name:
            self._store_call(lambda: profile_updates.resolve(
                session_dir, self._store_factory(), skip=[profile_updates.guest_id(name)]))
        self.bus.publish("participants", {"session": session_dir.name})

    def _offer_guest_voice(self, session_dir: Path, name: str, final_id: str | None = None) -> None:
        """A speaker was named after one of the meeting's guests (label only): keep their voice
        as a pending update so the user can choose to save it. Not while recording (the engine
        does it when the recording ends) and never with ``[profiles] update = "off"``."""
        from steno import ops

        if (self.cfg.profiles.update == "off" or session_dir.name == self.recorder.active_session()
                or not any(participants.same_name(g, name)
                           for g in participants.read(session_dir).guests)):
            return
        min_s = self.cfg.profiles.auto_update_min_s
        try:
            if final_id is None:
                ops.sync_guest_voices(session_dir, [name], min_s, refresh=True)
            else:
                item = ops.guest_voice_of_final(session_dir, final_id, name, min_s)
                if item is not None:
                    profile_updates.put_guest(session_dir, item)
        except Exception:  # the voice is optional: the naming itself worked
            log.exception("Could not keep the voice of the guest %s", name)

    def name_speaker(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        from steno import ops

        d = self._session_dir(session_id)
        name = clean_name(body.get("name"))
        spec = body.get("speaker")
        save = body.get("save_profile", False)
        if not isinstance(spec, str) or not isinstance(save, bool):
            raise ApiError(400, "speaker must be text and save_profile true or false")
        if body.get("view") == "final":
            return self._name_final(session_id, d, spec, name, save)
        cluster = labels.parse_cluster_spec(spec)
        if cluster is None:
            raise ApiError(400, f"not a speaker cluster: {spec!r}")
        try:
            if save:  # biometric: learns the voice into an encrypted profile
                res = self._store_call(
                    lambda: ops.name_cluster(d, cluster, name, self._store_factory()))
                note = (f"{name}: voice profile {'created' if res.created else 'extended'} "
                        f"from {res.used} segment(s)")
                self._note_participant(d, res.profile.id, res.profile.name)
            else:  # label only, this session, nothing biometric stored
                session_labels = labels.SessionLabels(d)
                root = session_labels.resolve_root(cluster)
                ids = labels.effective_speaker_ids(d, transcript.read_segments(d))
                if root not in ids.values():
                    raise ApiError(400, f"session has no speaker {root}")
                session_labels.set_cluster_name(root, name, None)
                labels.regenerate_markdown(d)
                note = f"{name}: named in this session only"
                self._offer_guest_voice(d, name)
        except ops.OpsError as exc:
            raise ApiError(400, str(exc)) from exc
        self.bus.publish("names", {"session": session_id})
        return {"ok": True, "message": note}

    def _name_final(self, session_id: str, d: Path, spec: str, name: str,
                    save: bool) -> dict[str, Any]:
        from steno import ops

        final_id = labels.parse_cluster_spec(spec)
        if final_id is None:
            raise ApiError(400, f"not a speaker cluster: {spec!r}")
        try:
            res = self._store_call(lambda: ops.name_final_speaker(
                d, final_id, name, self._store_factory() if save else None, save_profile=save))
        except ops.OpsError as exc:
            raise ApiError(400, str(exc)) from exc
        self._note_participant(d, res.profile.id if res.profile is not None else None,
                               res.profile.name if res.profile is not None else None)
        if res.profile is None:
            self._offer_guest_voice(d, name, final_id)
        note = f"{name}: " + (
            f"voice profile {'created' if res.created else 'extended'} ({res.windows} windows)"
            if res.profile is not None else "named in this meeting")
        try:  # finalize again so the final labels carry the name (seconds)
            self.jobs.submit("finalize", d.name, d, {})
            note += "; updating the transcript"
        except (JobBusy, KeyError):
            note += "; run Finalize to update the transcript"
        self.bus.publish("names", {"session": session_id})
        return {"ok": True, "message": note}

    # -- who is this? (reassign speakers) -----------------------------------------------

    def reassign(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        """``{seq? | speaker?, scope: "line" | "from" | "all", name? | profile?, guest?, view?}``:
        say who spoke a line, from this line on, or in all lines of its speaker. Works while
        recording and afterwards, on the live or the final transcript (``view``, default: the
        one the page shows). Stored as corrections on top of the labels (``labels.add_rules``);
        no voice profile is touched, and a voice is only offered after the meeting
        (``ops.sync_reassigned_voices``). See ``docs/app.md``."""
        from steno import finalize, ops

        d = self._session_dir(session_id)
        scope = body.get("scope", "all")
        if scope not in ("line", "from", "all"):
            raise ApiError(400, "scope must be line, from or all")
        view = body.get("view")
        if view not in (None, "live", "final"):
            raise ApiError(400, "view must be live or final")
        has_final = finalize.has_final(d)
        ns = view or ("final" if has_final else "live")
        if ns == "final" and not has_final:
            raise ApiError(404, "this session has no final transcript")
        running = self.jobs.running()
        if running is not None and running.session == d.name and running.kind in (
                "finalize", AUTO_JOB):
            raise ApiError(409, "the transcript is being finalized; try again when it is done")
        seq, speaker = body.get("seq"), body.get("speaker")
        if (seq is None) == (speaker is None):
            raise ApiError(400, "send either seq (a line) or speaker (its speaker id)")
        if seq is not None and (not isinstance(seq, int) or isinstance(seq, bool)):
            raise ApiError(400, "seq must be a whole number")
        if speaker is not None and (not isinstance(speaker, str) or not speaker):
            raise ApiError(400, "speaker must be a speaker id")
        if speaker is not None and scope != "all":
            raise ApiError(400, "a speaker id can only be changed for all its lines")
        to = self._reassign_target(body)

        segs = (finalize.read_final_resolved(d) if ns == "final"
                else labels.resolve_segments(d, transcript.read_best(d)))
        anchor = next((x for x in segs if (x.seq == seq if seq is not None
                                           else x.speaker_id == speaker)), None)
        if anchor is None:
            raise ApiError(404, "no such line" if seq is not None else "no such speaker")
        named = anchor.speaker.strip().casefold()
        same = [x for x in segs if x.speaker.strip().casefold() == named]  # what the page groups
        ids = sorted({x.speaker_id for x in same if x.speaker_id}) or []
        new_id = labels.target_id(to)
        rules: list[dict[str, Any]] = []
        count = 0  # lines that change now (a speaker rule also covers the lines still to come)
        if ns == "final" or scope == "line" or not anchor.speaker_id:
            if scope == "line":
                moved = [anchor]
            elif scope == "from":
                moved = [x for x in same if x.t_start >= anchor.t_start - 0.05]
            else:
                moved = same
            for x in moved:
                if x.speaker_id == new_id:
                    continue
                rule = {"source": x.source, "t_start": x.t_start, "t_end": x.t_end, "ns": ns,
                        "to": to}
                if ns == "final":
                    rule["was"] = x.speaker_id or ""
                rules.append(rule)
            count = len(rules)
        else:
            start = anchor.t_start if scope == "from" else 0.0
            rules = [{"speaker": i, "from": start, "to": to} for i in ids if i != new_id]
            count = sum(1 for x in same if x.speaker_id != new_id and x.t_start >= start - 0.05)
        if not rules:
            raise ApiError(400, f"these lines are already shown as {to['name']}")
        try:
            labels.add_rules(d, rules)
        except labels.ReassignError as exc:
            raise ApiError(409, str(exc)) from exc

        # a recognised person who was wrong for (part of) the meeting is not matched any more
        left = []
        if scope != "line":
            left = sorted({i[len(labels.PROFILE_PREFIX):] for i in ids
                           if i.startswith(labels.PROFILE_PREFIX) and i != new_id
                           and _PROFILE_ID_RE.match(i[len(labels.PROFILE_PREFIX):])})
        for pid in left:
            participants.update(d, exclude=pid)
        self._reassign_people(d, to)
        recording = session_id == self.recorder.active_session()
        offer = None
        if not recording:
            try:
                ops.clean_pending(d)
                if self.cfg.profiles.update != "off":
                    self._store_call(lambda: ops.sync_reassigned_voices(
                        d, self.cfg.profiles.auto_update_min_s))
                offer = next((r for r in profile_updates.summary(d)
                              if r["id"] == profile_updates.guest_id(to["name"])), None)
            except Exception:  # the voice is optional: the correction itself worked
                log.exception("Could not keep the voice of %s", to["name"])
        try:
            ops.regenerate_markdown_files(d)
            projects.sync(d, recording=recording, docs=False)
        except Exception:
            log.exception("Could not update the transcript files of %s", session_id)
        self.bus.publish("participants", {"session": session_id})
        self.bus.publish("names", {"session": session_id})
        stale = [k for k, name in (("summary", "summary.md"), ("to-do", "todo.md"))
                 if (d / name).is_file()]
        message = f"{to['name']}: {count} line{'s' if count != 1 else ''}"
        if scope != "line" and ns == "live" and recording:
            message += " and what they say next"
        if recording and self.cfg.profiles.update != "off":
            message += "; the voice can be saved after the meeting"
        if stale:
            message += f"; the {' and '.join(stale)} still use the old name, make it again"
        return {"ok": True, "message": message, "name": to["name"],
                "profile": to.get("profile_id"), "lines": count, "stale": stale,
                "offer": offer, "excluded": left}

    def _reassign_target(self, body: dict[str, Any]) -> dict[str, Any]:
        """The person a correction points at: an enrolled person (``profile``, or a ``name`` that
        is one) or a name given by hand (a guest without a voice profile)."""
        profile = body.get("profile")
        people = self._store_call(lambda: self._store_factory().list())
        if profile is not None:
            person = next((p for p in people if p.id == profile), None) \
                if isinstance(profile, str) and _PROFILE_ID_RE.match(profile) else None
            if person is None:
                raise ApiError(400, f"no such person: {profile}")
            return {"name": person.name, "profile_id": person.id}
        name = clean_name(body.get("name"))
        person = next((p for p in people if participants.same_name(p.name, name)), None)
        if person is not None:  # typing the name of somebody in People is picking them
            return {"name": person.name, "profile_id": person.id}
        clean = participants.clean_guest(name)
        if clean is None:
            raise ApiError(400, "a name can have letters, digits, spaces and . , ' ( ) -")
        return {"name": clean}

    def _reassign_people(self, d: Path, to: dict[str, Any]) -> None:
        """The person (or guest) a line was moved to joins the meeting's list when it has one
        (an empty list means everybody, so adding one would wrongly narrow it)."""
        if not participants.read(d).restricts:
            return
        pid = to.get("profile_id")
        if pid:
            participants.update(d, add=pid, remove_guest=to["name"])
        else:
            participants.update(d, add_guest=to["name"])

    # -- jobs ---------------------------------------------------------------------

    def start_job(self, session_id: str, body: dict[str, Any]) -> dict[str, Any]:
        d = self._session_dir(session_id)
        kind = body.get("kind")
        if kind not in self.jobs.kinds or kind == AUTO_JOB:
            raise ApiError(400, f"unknown job kind (use one of: {', '.join(self.jobs.kinds)})")
        params: dict[str, Any] = {}
        if kind == "finalize":
            speakers = body.get("speakers")
            if speakers is not None:
                if (not isinstance(speakers, int) or isinstance(speakers, bool)
                        or not 1 <= speakers <= MAX_SPEAKERS):
                    raise ApiError(400, f"speakers must be a whole number 1-{MAX_SPEAKERS}")
                params["speakers"] = speakers
            if session_id == self.recorder.active_session():
                raise ApiError(409, "stop the recording before finalizing it")
            if self._finalize_needs_audio() and not any(d.glob("audio-*.flac")):
                raise ApiError(400, "no kept audio in this session; record with Keep audio")
        elif kind == "todo" and body.get("person") not in (None, ""):
            params["person"] = clean_name(body.get("person"), "person")
        try:
            job = self.jobs.submit(kind, d.name, d, params)
        except JobBusy as exc:
            raise ApiError(409, str(exc)) from exc
        return {"job": job.as_dict()}

    def job_list(self) -> dict[str, Any]:
        return {"jobs": self.jobs.list()}

    # -- people -------------------------------------------------------------------

    def people(self) -> dict[str, Any]:
        profiles = self._store_call(lambda: self._store_factory().list())
        return {"people": [
            {"id": p.id, "name": p.name, "embeddings": len(p.embeddings), "created": p.created,
             "updated": p.updated}
            for p in profiles
        ]}

    def _profile(self, store: ProfileStore, profile_id: str):
        if not _PROFILE_ID_RE.match(profile_id):
            raise ApiError(404, "no such person")
        profile = self._store_call(lambda: store.get(profile_id))
        if profile is None:
            raise ApiError(404, "no such person")
        return profile

    def person_rename(self, profile_id: str, body: dict[str, Any]) -> dict[str, Any]:
        new = clean_name(body.get("name"))
        store = self._store_factory()
        profile = self._profile(store, profile_id)
        renamed = self._store_call(lambda: store.rename(profile.name, new))
        count = 0
        for info in transcript.list_sessions():  # same as `steno people rename`
            if labels.SessionLabels(info.dir).rename_profile(renamed.id, renamed.name):
                labels.regenerate_markdown(info.dir)
                count += 1
        self.bus.publish("names", {"session": None})
        return {"ok": True, "message": f"renamed to {renamed.name} ({count} session(s) updated)"}

    def person_delete(self, profile_id: str) -> dict[str, Any]:
        store = self._store_factory()
        profile = self._profile(store, profile_id)
        self._store_call(lambda: store.delete(profile.name))
        return {"ok": True, "message": f"deleted {profile.name} and their voice data"}

    def enroll_start(self, body: dict[str, Any]) -> dict[str, Any]:
        """Record the microphone for a new person, or to add voice to an existing one."""
        name = clean_name(body.get("name"))
        seconds = body.get("seconds", DEFAULT_SECONDS)
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
            raise ApiError(400, "seconds must be a number")
        found = self._store_call(lambda: self._store_factory().find_by_name(name))
        existing = body.get("existing", found is not None)
        if not isinstance(existing, bool):
            raise ApiError(400, "existing must be true or false")
        if existing and found is None:
            raise ApiError(404, "no such person")
        if not existing and found is not None:
            raise ApiError(409, f"{found.name} already has a voice profile; use Add voice on them")
        if found is not None:
            name = found.name  # keep the stored spelling
        try:
            self.enroller.start(name, float(seconds), existing)
        except EnrollError as exc:
            raise ApiError(409, str(exc)) from exc
        return {"enroll": self.enroller.snapshot()}

    def enroll_status(self) -> dict[str, Any]:
        return {"enroll": self.enroller.snapshot()}

    def enroll_cancel(self) -> dict[str, Any]:
        return {"enroll": self.enroller.cancel()}


def _language_info(session_dir: Path) -> dict[str, Any]:
    """``start`` mode, ``current`` mode and the ``changes`` ({t, language}) of a meeting."""
    import json

    try:
        meta = json.loads((session_dir / transcript.META_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    timeline = LanguageTimeline.from_meta(meta if isinstance(meta, dict) else {})
    info = timeline.as_meta()
    return {"start": info["language"], "current": timeline.current,
            "changes": info["language_changes"]}


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return None


def _types(p: projects.Project) -> list[dict[str, Any]]:
    """Subfolders with their folder, whether it is there and how many meetings it holds
    (archived ones included)."""
    return [{"name": t.name, "folder": str(p.type_dir(t)),
             "missing": not projects.type_available(p, t),
             "meetings": len(projects.type_meetings(p, t))} for t in p.types]


def _project_info(p: projects.Project) -> dict[str, Any]:
    meetings = [m for m in projects.list_meetings(p) if not _archived(m.session)]
    return {"id": p.id, "name": p.name, "path": str(p.path) if p.path is not None else "",
            "path_missing": p.path is not None and not p.path.is_dir(),
            "archived": p.archived, "meetings": len(meetings),
            "all_meetings": len(projects.all_meetings(p)), "types": _types(p),
            "last_at": _started_at(meetings[-1].session) if meetings else None}


def _opt_path(value: Any) -> str | None:
    """A folder path sent by the page (picked in the native dialog), or None."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str) or len(value) > MAX_PATH_LEN:
        raise ApiError(400, "folder must be a folder path")
    return value.strip()


def _archived(session_id: str) -> bool:
    d = transcript.resolve_session(session_id)
    return d is not None and projects.is_archived(d)


def _started_at(session_id: str) -> str | None:
    d = transcript.resolve_session(session_id)
    return transcript.load_session_info(d).started_at if d is not None else None
