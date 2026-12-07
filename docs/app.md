# Desktop app: how it is built

A map for working on the app (`steno app`). User-facing docs: [README](../README.md).

## Pieces

| Part | File | What it does |
|---|---|---|
| Window | `src/steno/ui/window.py`, `src/steno/ui/frame.py` | pywebview (WebView2) window around the local UI server; Windows 11 Acrylic backdrop (`apply_glass`); own title bar (`frame.py`: the caption strip is removed via `WM_NCCALCSIZE` and WS_SYSMENU, the window stays sizable so snapping/resizing/Win+arrows work; CSS `app-region: drag` on the header and brand row moves/snaps the window through WebView2's non-client region support; the page's minimize/maximize/close buttons call `Bridge.window_control`, close still asks while recording; any failure keeps the native title bar; WinForms would re-add the removed caption height on every restore from minimized/maximized, so rame.py keeps the last normal size and re-applies it right after a restore). The window opens centred above the taskbar and is moved inside the work area if needed (it_on_screen): a part that starts off screen is never painted and showed as a white rectangle; after a move the page is repainted once (stenoRepaint). A blank page loads first because that WebView2 setting applies from the next navigation, size fitted to the scaled screen, single instance (named mutex; a second start focuses the window), confirm on close while recording, log file `<data dir>/logs/app.log`. `Bridge` is the JS API (`window.pywebview.api.pick_folder()`, `open_folder(kind, ref, mtype)`: Explorer on a meeting (ref = session id), project (ref = project id), subfolder (ref = project id, mtype = its name; the nearest existing parent inside the project if the folder is not there yet) or the inbox (the data dir's `sessions/`); the path is worked out by `projects.folder_to_open` from ids and names, never taken from the page; `open_meeting_folder(session_id)` is the meeting shorthand); keep its attributes private (`_name`), pywebview exposes public ones to the page. |
| Server | `src/steno/ui/server.py` | stdlib `ThreadingHTTPServer` on 127.0.0.1, per-launch token (`X-Steno-Token`), Host/Origin checks, CSP, routes `/api/...` to `UiApp`, SSE at `/api/events`. |
| API | `src/steno/ui/api.py` | `UiApp`: plain methods returning JSON dicts or raising `ApiError`. |
| Recorder | `src/steno/ui/recorder.py` | Drives one `Engine` (same wiring as `steno record`, including refine models). Start into a project, pause/resume (samples replaced by silence, so the clock and kept audio stay aligned), mirrors `transcript.md` into the meeting folder every 2 s while recording. |
| Jobs | `src/steno/ui/jobs.py` | One background job at a time (finalize, clean, summary, todo, and `auto`: the after-meeting chain from Settings). |
| Projects | `src/steno/projects.py` | Registry (`<data dir>/projects.json`): projects are labels (optional linked folder, archived flag); subfolders are any folder on disk, meetings get `<subfolder folder>/<YYYY-MM-DD title>/`; meetings without a subfolder stay in Steno only. See [formats](formats.md). |
| Mini strip | `src/steno/ui/window.py` (`MiniBridge`, `watch_mini`, `prepare_mini`, `save/restore_mini_place`), `src/steno/ui/static/mini.*` | Second pywebview window (196x34, frameless, always on top, no focus steal) made hidden at start. `watch_mini` polls the recorder: shown while `starting`/`recording`, except when the main window is the foreground window, after x (`MiniBridge.dismiss`, until the recording ends) or with `settings.mini_strip` off; hidden from `stopping` on. Page `/mini?token=` (own SSE stream): grip, dot (opens Steno), timer, level bars, Pause/Resume, Stop (also brings the main window forward), x. Dragging anywhere but a button moves it through `MiniBridge.drag_start/drag_to/drag_end` (Win32 `SetWindowPos`; pywebview's own drag region calls `SetWindowPos` with `None` and fails); the place is kept in `<data dir>/mini-strip.json` and used again if still on a screen. Excluded from screen capture (`WDA_EXCLUDEFROMCAPTURE`), rounded corners. |
| Settings | `src/steno/settings.py` | `<data dir>/settings.json`: `auto_finalize` (on: finalize after every recording; the default `[post]` modes need no kept audio), `auto_title` (on: name untitled meetings, see "Automatic title"), `auto_clean`, `auto_summary`, `auto_todo` (off by default), `glossary`, `title_language` (`en` default or `sv`: the language of automatic titles, whatever the meeting language), `theme`, `transparent`, `mini_strip` (on), `show_live_text` (on; off = draft lines are hidden while recording, see "Meeting language and live text"), `onboarded` (the first-run introduction has been shown; off until it is finished or skipped). |
| Shortcuts | `src/steno/shortcuts.py` | `steno install-shortcuts`: Start menu and desktop `.lnk` running `pythonw -m steno.cli app`. The icon (`steno.ico`, 16-256 px: dark rounded tile, orange four-bar wave) is drawn in code with numpy, bars snapped to whole pixels at small sizes. The app rewrites it on each start and sets it as window/taskbar icon with its own AppUserModelID (`Steno.Desktop`), so it does not show as Python. |
| Page | `src/steno/ui/static/` | `index.html`, `style.css`, `app.js`. Plain JS, no build step, no CDN, no web fonts, no inline scripts or styles (CSP). Only these three files are served (`STATIC_TYPES`). |

## API

All JSON, all need the token header. Errors: `{"error": "..."}` with a 4xx/5xx status.

| Method | Path | |
|---|---|---|
| GET | `/api/status` | recorder (`state`, `paused`, `project`, levels, elapsed, speaker, backlog, `language`, `language_loading`, `finishing`), running job, config summary (`languages`, `default_language`, `refine`) |
| GET/POST/DELETE | `/api/projects`, `/api/projects/<id>` | list (with `inbox` count, `types` with `folder`/`missing`, `archived`, `all_meetings`) / new project `{name, folder?}` (older form `{path, name?, create?}` still works) / forget (files stay) |
| POST | `/api/projects/<id>/update` `{name?, folder?, archived?}` | rename, link (`folder` path) or unlink (`folder: null`) a folder, archive or restore |
| POST | `/api/projects/<id>/subfolders` `{folder, name?, create?}` | add a subfolder: an existing folder anywhere, or `create` a new folder `name` inside `folder`; one folder per subfolder |
| POST | `/api/projects/<id>/subfolders/rename` `{name, new_name}`, `/subfolders/folder` `{name, folder}` | rename (folder stays) / Change folder… (refused while the old folder holds meetings; meetings already moved along are relinked) |
| POST | `/api/projects/<id>/types` `{types: [{name, folder?}]}` | older form: replace all subfolders (relative folders inside a linked project folder) |
| POST | `/api/projects/<id>/types/delete` `{name, meetings?}` | remove a subfolder from Steno; `meetings: true` (default) also deletes its meetings (Steno's files only), else they stay in the project, kept in Steno; folders always stay |
| POST | `/api/projects/<id>/delete` `{meetings}` | remove the project from Steno; its meetings go to the inbox, or with `meetings: true` are deleted; an older project's `Steno/` loses Steno's own files once empty of meetings; folders and own files stay |
| POST | `/api/projects/<id>/folder` `{folder}` | can the next recording go into this existing folder? `{folder, name, type, title}` or 400 with the reason (`projects.check_existing_folder`) |
| POST | `/api/inbox/delete` | delete every inbox meeting the app shows (not the archived ones) |
| GET | `/api/projects/<id>/meetings` | oldest first (`folder` empty = kept in Steno); id `inbox` = sessions that belong to no project |
| POST | `/api/record/start` `{project?, type?, title?, folder?, mic, loopback, keep_audio, auto_title?, participants?, guests?, speakers?, language?}`, `/api/record/pause`, `/resume`, `/stop` | `auto_title` defaults to the setting; the recorder snapshot carries it. `folder`: record into that existing meeting folder (its subfolder decides the type; the title defaults to the folder name without its date, so it is never auto-titled). `participants`: list of voice profile ids that exist (else 400), `guests`: names of people without a voice profile (a list of valid names, none may already be in People, else 400), `speakers`: expected number of speakers (whole number 1-20, else 400); all go to `participants.json` of the new session (see "Participants") |
| POST | `/api/record/language` `{language}` | change the language of the meeting being recorded: `sv`, `en` or `auto` (400 for anything else, 409 when not recording or when the meeting's model cannot switch, i.e. a legacy `[asr] language = "de"`); `record/start` takes the same `language` (default: the dock's choice, else `[asr] language`). Applies to speech from now on; the other model loads in the background (`language_loading`). See "Meeting language and live text" |
| POST | `/api/record/auto_title` `{enabled}` | switch the automatic title of the meeting being recorded (409 when not recording) |
| GET | `/api/llm/status` (`?refresh=1`) | `{llm: {state, method, plan, detail, login_running}}`, see "AI status" |
| POST | `/api/llm/login`, `/api/llm/install` | open `claude auth login` in a visible console / open the Claude Code install page in the default browser (a fixed address) |
| GET | `/api/sessions/<id>` | segments (clean text when fresh, else final, else best live; each has `refined`), speakers, title, project, summary/todo text, `participants`, `language` `{start, current, changes: [{t, language}]}` |
| GET/POST | `/api/sessions/<id>/participants` | `{participants: {profiles: [ids], guests: [names], count}}`. POST `{profiles?, guests?, add?, remove?, add_guest?, remove_guest?, count?}`: replace the lists / add or remove one person (must exist, else 400) or guest (a valid name that is not in People, else 400) / set the expected number of speakers (`null` clears it); adding to a meeting without any entry starts the list with the people the meeting already recognised; works while recording and afterwards; sends the SSE event `participants` |
| GET/POST | `/api/sessions/<id>/profile-updates` | voice profile update after the meeting (see "Voice profile update"). GET: `{updates: [{id, name, samples, seconds}]}` (no biometric data; empty while recording); a guest row also has `guest: true`, `reason` (why it cannot be applied) and `existing` (name of the person who has that name by now, else null). POST `{apply?, skip?}` (each a list of person ids, guest ids or `"all"`): apply adds the pending samples to those profiles (a guest becomes a new profile, or is added to the existing one), skip discards them; both delete what they handled. Returns `{applied: {id: n}, updates: [...still pending]}`; 400 for no choice / a person in both lists / applying a guest that has a `reason`, 409 while recording. `GET /api/sessions/<id>` carries the same list as `profile_updates` |
| GET | `/api/sessions/<id>/doc/summary`, `/doc/todo` | `{markdown}` |
| POST | `/api/meetings/<id>/rename` `{title}`, `/api/meetings/<id>/move` `{project, type?}` | renames/moves the meeting folder (no `type` = in the project without a folder, Steno's files leave the old folder; `project: "inbox"` = back to the inbox, see below) |
| POST | `/api/meetings/<id>/save` `{folder}` | Save to… an existing meeting folder that lies in a subfolder of any project (an untitled meeting takes the folder's name) |
| POST | `/api/meetings/<id>/archive` `{archived}` | hide/show it in the app (`archived.json` in the session dir; files stay) |
| DELETE | `/api/meetings/<id>` | deletes the session dir and Steno's files in its meeting folder for good; the folder goes only when nothing else is left in it (not while recording it or while a job runs on it) |
| POST | `/api/sessions/<id>/jobs` `{kind}` | `finalize`, `clean`, `summary`, `todo` |
| POST | `/api/sessions/<id>/name` `{speaker, name, save_profile?, view?}` | name a speaker (optionally into a voice profile); `view: "final"` names a final speaker (`ops.name_final_speaker`: the name goes to the live cluster overlapping its turns, the voice is learned from the window embeddings inside its turns) and queues finalize again. `GET /api/sessions/<id>` says which labels the lines carry in `speaker_space` (`final` / `live`) |
| POST | `/api/sessions/<id>/reassign` `{seq? \| speaker?, scope?, name? \| profile?, view?}` | "Who is this?", see "Reassign speakers": `scope` `line` / `from` / `all` (default `all`), a line `seq` or (only for `all`) a `speaker` id, the target an enrolled person `profile` (id) or a `name` (a name that equals somebody in People is that person, else a guest: letters, digits, spaces and `.,'()-`), `view` `live` / `final` (default: what the page shows). 400 for bad input or when the lines already show that name, 404 for an unknown session, line or speaker (or `final` without a final transcript), 409 while a finalize job runs on the meeting. Allowed while recording. Returns `{message, name, profile, lines, stale, offer, excluded}`; sends `participants` and `names` |
| GET/POST | `/api/settings` | read / update (partial) |
| GET/POST/DELETE | `/api/people`, `/api/people/<id>/rename`, `/api/people/<id>` | voice profiles |
| POST | `/api/people/enroll` `{name, seconds?, existing?}` | record the microphone (10-120 s, default 30) into a new person or add voice to an existing one; 409 while a meeting is recorded or another enrolment runs |
| GET | `/api/people/enroll` | state of the enrolment: `{enroll: {state, name, elapsed_s, seconds, level, message, created, speech_s}}`, state `idle`, `preparing`, `recording`, `processing`, `done` or `error` |
| POST | `/api/people/enroll/cancel` | finish early: processes what was recorded if >= 10 s, else cancels |

SSE events: `hello`, `status`, `segment` `{session, segment}`, `revision` `{session, seq, text}`
(refined text of a line: swap in place), `refined` `{session, seqs}` (lines a refine window went through, also those whose text stayed: they have no revision), `job`, `names`, `participants` `{session}` (the list of a meeting changed: ask `/api/sessions/<id>/participants`), `sessions`, `projects`, `settings`, `llm` (Claude status may have changed: ask `/api/llm/status` again), `enroll` (the enrolment state above, about 4 times a second while recording).

## Meeting language and live text

- **Three modes per meeting** (`steno.language`): `sv` ("Svenska", default; KB-whisper with the
  Swedish prompt, English words inside Swedish sentences work, refine/finalize still check each
  30 s chunk for a longer English stretch with `[refine] detect_english`), `en` (a multilingual
  Whisper, `language="en"`, no Swedish prompt: `[asr] english_model` live, `[refine]
  english_model` refine, `[post] english_model` finalize; the refine fallback for English is the
  live English model), `auto` (for meetings whose language changes in whole stretches: live
  detects Swedish or English per utterance with the multilingual model and decodes with the
  matching one (utterances under 1.5 s keep the previous language); refine/finalize detect per
  30 s chunk, merge neighbours of one language and decode each range with its model). Auto
  detects with the multilingual model, not KB: a Swedish fine-tune is a poor judge of English,
  and its Nordic-language guesses are folded into Swedish (`asr.pick_sv_en`).
- **Dock**: a compact segmented control `Sv | En | Auto` (`#lang-idle` in the options group,
  `#lang-live` in the recording bar), visible before and during recording; each button has a tooltip.
  Before recording the choice is remembered per project subfolder (`steno-lang-<project>-<type>`
  in the page's storage, like People); during recording a click calls `POST /api/record/language`
  and is not remembered. While the first switch loads the other model the control pulses and the
  status reads "Loading the English model..." (`language_loading`); text for the new language
  appears once it is loaded.
- **Stored with the session** (`session.json`: `language` = starting mode, `language_changes` =
  `[{t, language}]` in session seconds; written at once on a change, see formats.md). The engine
  (`Engine.set_language`, `timeline`) decodes each live utterance by the mode at its start time;
  `LanguageRouter` (`steno/language.py`) holds one model per language (loaded lazily, one lock per
  model so a load never blocks the other language), and the refine worker and `finalize` pass the
  session time of their audio (`start_s=` / `at=`) so every range is decoded with the language
  active then. `create_live` / `create_refine_models(cfg, timeline)` / `finalize._default_transcriber`
  build routers over the same timeline; a legacy two-letter `[asr] language` runs the single
  model as before and cannot switch.
- **Show live text** (Settings > While recording, `show_live_text`, default on). Off: while a
  meeting is recorded (`recording` and `stopping`), the page lists only lines the refine pass has
  been through (`refined` in the session payload and `segment` dicts, the `revision` and `refined`
  events; `Recorder.refined_seqs()` keeps lines refined without a text change) plus a "Listening -
  text appears after refinement" note. All lines stay in `detail.segments`, so speaker chips keep
  counting them; with refine disabled in the config the setting has no effect. Lines refine skipped
  while far behind show up at Stop (they are refined then, see below).
- **Stop pass** (`[refine] stop_budget_s = 0`, the default): at Stop the remaining speech, plus
  any speech skipped while far behind during the meeting, is refined with the main model however
  long it takes (no fallback model, no 180 s limit; a window the fallback had begun is redone).
  A budget > 0 keeps the old behaviour (fallback model beyond that estimate, 180 s limit). The
  recorder snapshot has `finishing` while stopping (`Engine.finishing()`: `stage`
  `transcribing` | `refining`, `pending`, `refine_total_s`, `refine_left_s`, `eta_s`); the dock
  shows "Finishing transcript... N %" with a thin bar, the estimated time as its tooltip.

## Speakers and kept audio

- Lines keep one text colour. A live speaker guess that may still change (`provisional`) gets a
  small "?" after the name; "Speaker N" is an unnamed one.
- Finalize runs after every recording by default (`auto_finalize`) and needs no kept audio
  (`diar.bin` / `windows.bin` from the live run); only `[post] diarization = "thorough"` or
  `asr_mode` longform/selective need it, and the API only asks for audio then.
- The dock has a visible Keep audio toggle (on until Steno closes, never remembered): the raw
  recording stays in the session dir in the data dir, e.g. to compare speech models later.
- Pressing Record clears the recorder's session id until the new one exists, and the page only
  opens a session that is recording and differs from the previous one.

## Interrupted meetings (crash recovery)

`src/steno/recover.py`. A recording that never stopped (the computer died, the app was killed)
keeps its transcript lines, revisions and window embeddings, but `session.json` has no `ended_at`
and the kept `audio-*.flac` files have no final header (no length: seeking fails and
`soundfile.read`, which finalize uses, cannot load them). When the app starts
(`UiApp.start_recovery`, a background thread) every session without `ended_at` that is not being
recorded and has had no file written for 2 minutes (another process may still be recording) is
recovered: each torn FLAC is copied frame by frame (4096 samples a read, so at most that much of
the torn end is lost) into a complete file that replaces the old one only after it decodes to the
same number of samples; then `ended_at` = start + the later of the last line's end and the audio
length, plus `recovered` (when). The meeting folders are updated, and the after-recording chain
from Settings (finalize, clean-up, summary, to-do) runs for the latest recovered meeting, as a
normal Stop would have.

## Participants (who is in the meeting)

`src/steno/participants.py`, file format in [formats](formats.md) (`participants.json`: profile ids,
guest names and an expected speaker count, no biometric data). A *guest* is somebody in the meeting
who has no voice profile (yet): a name only.

- **One person per source** (`sources` in `participants.json`): a stream that holds only one
  person, e.g. a two-person call where the microphone is only the user and the system audio only
  the other side. Set before recording in the dock row's `+ Add` menu (remembered per subfolder
  with the people, sent as `sources` in `/api/record/start`; the pinned person joins the list and
  their chip carries a "mic" / "system" tag), or in the meeting's `+ Add` menu ("One person per source": one select per
  stream, "Anyone" = recognise voices as usual) or from "Who is this?" with the scope
  "Everyone on <source>". `POST /api/sessions/<id>/participants` `{sources: {loopback: {profile}
  | {name} | null}}`. The label layer (`labels._RuleIndex`) shows every line of that stream as
  the person, live, refined and final, before the user's line corrections (which still win); the
  live tracker skips recognition and clustering for it (`SpeakerTracker._pinned`) but still
  stores the windows and pools an enrolled person's voice. A guest's lines count as moved, so
  their voice is offered after the meeting like any correction. Works retroactively: setting it
  after the meeting relabels the meeting without finalizing again.

- The dock's "who" row (`#dock-who`, `renderWho` / `whoState` / `whoChange` in app.js) sits above the
  controls and is visible both before and during a recording, also at 420 px:
  `Speakers [1 2 3 4 +]` then one chip per chosen person (colour dot, name, x; guests carry a small
  "guest" tag) and `+ Add`. The count control (`countControl`) is one segmented control: clicking the
  chosen value again clears it ("not set"), `+` turns into a small number field for 5-20 (the
  chosen number then shows in its place; emptying the field clears it). `+ Add` opens a menu
  (`addMenuItems`): the people from People who are not in yet, then "New person (no voice sample
  yet)" with a name field (Enter adds; a name that is already in People adds that person instead).
  Before recording the choice is remembered per project subfolder (`steno-ppl-<project>-<subfolder>`
  in `localStorage`: `{p: ids, g: guest names, n}`; a guest whose name is in People by now is read
  as that person) and sent as `participants` / `guests` / `speakers` with `record/start`. While
  recording the same row shows and edits the running meeting: it is read from
  `GET /api/sessions/<id>/participants` (`S.live`, refreshed on the SSE event `participants`) and
  every change is a POST there, so live matching picks it up within a few seconds; it is disabled
  while the recorder starts or stops. The row replaces the old People button and the stepper that
  was hidden in its menu.
- Choosing nobody means everybody is matched. Any entry narrows matching to the chosen people; a
  list of guests only matches no enrolled person at all.
- Recording: `Recorder.start(participants=...)` hands it to the engine (`Engine.participants`),
  which writes the file right after the session dir is created, before the `SpeakerTracker`
  exists. The tracker (`participants_dir`) re-reads the file in `_maybe_reload` (every 5 s, the
  profiles only when mtime/size changed) and filters the profiles given to both matchers
  (windows and cluster centroids) to the list; `count` is applied to
  `SessionClusterer.max_speakers`. A cluster already bound to a person stays bound when that
  person is taken out of the list.
- Guests are assigned to a speaker (label layer: a cluster named after them in `speakers.json`, no
  profile, no voice stored) in two ways: automatically by the tracker (`_assign_guests`, after every
  segment and at the end) when it is unambiguous (exactly one unassigned guest, exactly one unnamed
  and unbound cluster, confirmed, at least `cluster_match_s` of speech, and `count` not larger than
  people plus guests); otherwise by the user through the namer, which lists unassigned guests as
  quick picks next to the people who have not been heard ("Is it ..."; picking a guest leaves
  "Remember voice" off). Naming never creates a profile for a guest on its own.
- After the meeting: `finalize_session` uses `count` as `num_speakers` when none is given and
  restricts its `ProfileMatcher` to the list (guests only: no profiles); names of live clusters,
  guests' included, are carried into the final transcript as usual. `ops.refine_session`
  (`steno refine`) does not use the list.
- Naming a speaker as a person (`POST /api/sessions/<id>/name` with `save_profile`; a typed name
  that equals an existing person adds the voice to that profile, `ops.name_cluster` /
  `name_final_speaker` use `find_by_name`) adds the person to the list when it is not empty
  (`UiApp._note_participant`, which also removes a guest of that name and its pending voice).
  Naming never starts a list: that would narrow matching.
- The meeting head's "+ Add" (below) uses the same menu and, under it, the same segmented count
  control ("Speakers expected").

## Reassign speakers ("Who is this?")

Any speaker can be corrected, during and after the meeting: an unnamed cluster, somebody the
recognition found (`P:<id>`, also a wrong match: an English lecture by a guest teacher taken for an
enrolled person) and the speakers of the final transcript. Code: `steno.labels` (the layer),
`UiApp.reassign`, `ops.sync_reassigned_voices` / `clean_pending`, `openReassign` in app.js.

- **UI**: click the speaker's name on a line or a speaker chip in the pinned head: a menu
  (`openReassign`, a normal `showMenu` popover, narrow friendly). First which lines change, as a
  radio list: "All lines of <name>" (the default from a chip and for an unnamed speaker),
  "From this line on" (this speaker's lines from the clicked one; only offered when it differs
  from "all"), "This line only" (the default for a named speaker clicked on a line). Then who:
  people chosen for the meeting and its guests, names other lines of the transcript already
  carry, the rest of People, and a "Type a name" field (Use). A person already shown on the
  lines is disabled. Picking is the action: it sends `POST .../reassign`, shows the message as a
  toast and rebuilds the meeting. For an unnamed live speaker or final speaker the menu also has
  "Remember this voice now" (only with "all"): that still calls `POST .../name` and learns the
  voice at once, as the old namer did.
- **Where it is stored**: `reassign.json` (see [formats](formats.md)): an ordered list of
  corrections, the last matching one wins and a later correction sees the result of an earlier
  one, so "all lines of Bob" after fixing one line leaves that line alone. Nothing biometric,
  no voice profile changes. `labels.resolve_segments` (live) and `labels.resolve_final` (final;
  `finalize.read_final_resolved`) apply it last, so the page, `steno show`, summary, to-do and
  clean-up (`llm.load_source_transcript`), `transcript.md`, `final.md`, `clean.md` and the meeting
  folder copy all show the corrected names (`ops.regenerate_markdown_files` + `projects.sync`
  run after each change). Summary and to-do text already made keep the old name: the response
  lists them in `stale` and the toast says to make them again. `final.jsonl` itself is never
  rewritten by a correction.
  - Live view: `line` is a correction for that line's time span; `from` and `all` are a
    correction for the speaker id (with a start time), so lines that are still being recorded and
    lines of later finalize runs follow it.
  - Final view: final ids are renumbered by every finalize, so `from` / `all` become one
    correction per final line (matched by time span and the final speaker it was made for). They
    also move the live lines they cover (a line moves when the span covers more than half of it).
- **A wrong match is let go** (`from` / `all` away from `P:<id>`): the person goes into
  `participants.json` `excluded`: live matching and finalize skip them (`participants.restrict`),
  `SpeakerTracker` learns nothing for them at the end, and the voice the session had collected as
  that person becomes an ordinary session speaker named after the chosen name
  (`SpeakerTracker._release_person`, so its next lines are not "Speaker N"). Putting the person
  back with "+ Add" matches them again. A single line (`line`) leaves matching alone but drops the
  windows of that line from the person's pending samples (`ops.clean_pending`). The chosen
  person or guest joins the meeting's list only when it has one (an empty list means everybody).
- **Finalize again**: `finalize.live_names` counts every corrected live line as a name set by
  hand, so the final speaker that covers it carries the name (locked) even though finalize
  re-clusters; corrections made in the final view are kept by time and re-applied to the new
  final lines. If the new clustering cuts a speaker differently, a final line that is covered by
  less than half of a correction keeps the label finalize gave it.
- **Voice learning stays opt-in**: after the meeting (and at the end of a recording,
  `SpeakerTracker._offer_reassigned_voices`) the window embeddings of exactly the corrected lines
  become a pending update: a new name or guest is "Save voice for <Name>", an enrolled person is
  "Add these samples to <Name>" (both guest-style entries, switched off, nothing is applied
  without the user's choice; too little speech means no offer, `offer` is null). With
  `[profiles] update = "off"` there is no offer.

## Voice profile update (confirmed after the meeting)

`src/steno/profile_updates.py`, files in [formats](formats.md) (`profile-updates.bin` encrypted,
`profile-updates.json` plain summary). A meeting can teach the voice profiles of the people it
recognised, but a wrong recognition would teach a wrong voice, so `[profiles] update` defaults to
`"ask"` (`"auto"` = add at once, `"off"` = never; the old `auto_update = false` reads as `off`).
There is no switch in Settings: it is `config.toml` only.

- `SpeakerTracker.close` (`_grow_profiles`) computes the same candidates `ProfileStore.grow` would
  add (`ProfileStore.candidates` -> `select_growth`: min speech, min score, diversity, at most
  `auto_update_max` per person) and in `ask` mode stores them with the speech seconds instead.
  Naming a speaker (`ops.name_cluster`, `name_final_speaker`) is an explicit action and still adds
  its voice immediately.
- The finished meeting shows a notice under the pinned head (`m.updatesEl`, `renderUpdates` in
  app.js): "Update voice profiles from this meeting?", one switch per person with
  "n samples · duration", and Update (applies the switched-on people, discards the rest) / Skip
  (discards all). It disappears once nothing is pending.
- Guests of the meeting that a speaker was named after (see "Participants") are listed too, as
  "Save voice for <Name> (new person) · n samples · duration", or "Add these samples to <Name>" when
  a profile of that name exists by now. They start switched off: a new person is only saved if the
  user switches them on. With too little speech (below `[profiles] auto_update_min_s`, or fewer
  than 3 clear windows) the row is disabled and says why (`reason`); it can only be skipped. The
  candidates are the window embeddings of that speaker (`ops.cluster_voice`, or the turns of the
  final speaker when named in the final transcript: `ops.guest_voice_of_final`), outliers dropped
  (`ops.drop_outliers`), at most 30 diverse ones, stored encrypted next to the people's
  (`profile_updates.put_guest`). They are stored when the recording ends
  (`SpeakerTracker._offer_guest_voices`) and when a speaker is named after a guest later
  (`UiApp._offer_guest_voice`); never with `update = "off"`, and never applied without the user's
  choice (also with `update = "auto"`). Update creates the profile (`resolve`), moves the guest
  from the meeting's guests to its people and ties the named speaker to the new profile.
- `profile_updates.prune` (used by GET) drops people who no longer exist and shows current names;
  `resolve` applies with `add_embeddings` (the profile keeps at most 30 samples), tag
  `auto:<session id>`. The session dir holds the files, so deleting the meeting deletes them.

## AI status (Claude Code)

Every AI feature goes through the Claude Code CLI (`llm.run_claude`), so the app asks it whether it can work.

- `llm.probe_status` runs `claude auth status` (no tokens, no console window, 20 s timeout). The CLI is
  found with `llm.find_cli`: `PATH`, then `~/.local/bin`, `%APPDATA%\npm` and a few more, because the
  app runs under `pythonw` with its own PATH. The CLI exits 1 when logged out but still prints its
  JSON, so the output is read whatever the exit code. States: `ok` (`method`, `plan` from `authMethod`
  / `subscriptionType`; the account name is never read), `logged_out`, `missing` (no CLI), `error`
  (unknown; the buttons stay usable). `llm.StatusCache` keeps the answer 60 s; `?refresh=1` asks again.
- A job that fails with `LlmAuthError` (`llm.classify_failure`: "Failed to authenticate", OAuth
  expired, not logged in, invalid API key) invalidates the cache and sends the `llm` event, so the
  indicator turns at once. Failures read the JSON `result` of the CLI (exit code or `is_error`), not
  the raw output: auth -> "Not logged in to Claude: log in to use AI features.", credit balance /
  usage limit -> `LlmLimitError` with a short message. `clean` stops at the first auth error instead
  of trying every chunk.
- Other failures keep their reason: `classify_failure` writes the whole text to the log (WARNING) and
  keeps it in `LlmError.detail`; `str(error)`, which the job's `error` and the toast show, holds the
  first meaningful lines up to `llm.MAX_DETAIL` (1000) characters (`readable_detail`: blank lines, colour
  codes and stack frames dropped, cut with "..."). A JSON blob in the text (the CLI's `{"result": ...}`
  or `API Error: 400 {"error": {"message": ...}}`) is replaced by its message (`unwrap_json`).
  `ClaudeStatus.detail` uses the same cut.
- Login: `POST /api/llm/login` starts `claude auth login` with `CREATE_NEW_CONSOLE` (a visible window,
  not the hidden flags of normal calls); the user finishes the OAuth flow in the browser. One at a
  time. When that console exits the cache is invalidated and `llm` is sent. The page also polls
  `?refresh=1` every 3 s for up to 3 minutes. `POST /api/llm/install` opens the install page with
  `webbrowser` (the address is a constant in `llm.INSTALL_URL`, never taken from the page).
- UI: the sidebar footer has a small line above "On this computer" (`#side-llm`): dot + "Claude"
  (tooltip: method and plan) when ok, "AI off: not logged in" / "AI off: Claude Code not installed" in
  the danger colour otherwise; a click opens a menu (Log in to Claude / Install Claude Code, Check
  again). Settings has a "Claude" section with the same status and button. Summary, To-do and Clean up
  stay visible while AI is off, dimmed with a tooltip; a click shows the same menu instead of
  starting a job. A job error for a missing login shows the friendly message as it is.

## Summary and to-do files in a meeting folder

`summary.md` / `todo.md` are written to the session dir by the job; `projects.sync` then copies them
into the meeting folder (`_sync_doc`). The session dir's `synced.json` keeps, per file, the SHA-256 of
the text Steno last wrote there (`written`). The folder's file is replaced only while it still has that
text (or is missing). A file that differs is the user's (edited after the recording, or made before Steno
wrote one: no hash on record): it stays untouched and Steno's new version goes next to it as
`summary (Steno 2026-12-03 14-05).md` (a ` 2` is added inside the brackets if that name exists). That
happens only for a summary/to-do job (`DOC_JOBS`: `sync(aside=True)`), once per new version
(`aside_sha`), never for a rename, move or finalize. The job's `message` then ends with "summary.md in the
meeting folder has your changes, so it was kept; Steno's new version is saved as ..."; the toast uses the
warning look and stays 9 s. `synced.json` holds hashes and file names only. Deleting or moving the meeting
to the inbox removes Steno's `(Steno ...)` copies while they are unchanged, never the user's file.

## Model downloads

Every download is checked; nothing is downloaded outside this list.

| Model | Source | Check |
|---|---|---|
| Speaker embeddings (`[speakers] model`) | sherpa-onnx release (`speakers.download_model`) | pinned SHA-256 per file in `speakers.MODEL_SHA256` (only hashes verified against a known-good file; the default CAM++ model is not pinned yet); checked on the `.part` file before it is renamed; a mismatch deletes it and raises `SpeakerError`. A model that is not listed (NeMo models, your own file) installs with a warning in the log |
| pyannote segmentation 3.0 | sherpa-onnx release archive (`segmentation.ensure_model`) | `segmentation.SEG_SHA256` is checked before the archive is unpacked; `None` for now (GitHub gives no digest for it): download it once by hand and run `python -m steno.integrity <file>` to get the value to pin |
| Whisper models (ASR) | Hugging Face through faster-whisper | `huggingface_hub` checks size and hash of each file against the commit; the commit is pinned in `asr.PINNED_REVISIONS` for the models the defaults use and passed as `revision=` (a model id that is not listed, or a model already on disk under `<models dir>/org_name`, is used as before). Moving to newer weights means changing the commit there. A cache that was filled from another commit is fetched again once |
| Silero VAD | ships inside faster-whisper | not downloaded |

The helper is `steno.integrity` (`sha256_file`, `verify_sha256`, `IntegrityError`). Files that are
already in the models dir are not hashed again at every start. `scripts/benchmark_asr.py` (a dev tool)
still fetches models unpinned.

## Automatic title

A meeting the user did not name gets a title from its transcript after Stop (setting `auto_title`,
on by default; the dock has a per-meeting "Auto title" switch that starts from it).

- Dock: next to the title field, before and during recording (`#btn-autotitle`, `#btn-autotitle-live`).
  `record/start` takes `auto_title`; the recorder keeps it (`Recorder.auto_title`, also in the snapshot)
  and `POST /api/record/auto_title` changes it while recording. A typed title always wins (the
  recorder turns it off; the switch is shown off with a tooltip). The switch is disabled with the
  tooltip "AI off: ..." while Claude is not available, but its choice is kept: logging in during the
  recording is enough. Placeholder of the title field: "Title is written after the meeting" when the
  switch is on and Claude status is ok, else "Untitled meeting".
- Chain: `_after_recording` adds the `title` step right after `finalize` (before clean-up, summary and
  to-do) when the recording's `auto_title` is on, in the same `auto` job. `title` is also a normal job
  kind (`run_title` in `default_runners`).
- `run_title`: skips unless the meeting's title is still `projects.DEFAULT_TITLE` ("Meeting"; a title
  the user typed or set with Rename differs), asks `llm.suggest_title` (haiku from `[llm]`,
  prompt `prompts/title.md`: 2-6 words, main language of the text, no date/quotes/punctuation), checks
  the title again (the user may have renamed meanwhile) and applies it with `projects.rename_meeting`,
  so the meeting folder is renamed too (`YYYY-MM-DD <title>`) and the sidebar updates.
- Text sent: the best transcript (clean > final > live), `llm.sample_for_title`: all of it up to
  6000 characters, else the first 3/4 plus a piece from the middle after a `[...]` line; less than
  40 characters is never sent. The reply is cleaned (`llm.clean_title_reply`: first line, markdown,
  quotes, "Title:" label, trailing punctuation and path-illegal characters removed, at most 60
  characters cut at a word; "Meeting" / "Untitled" or more than 10 words is rejected).
- Failures are quiet (`QUIET_STEPS` in `api.py`): the meeting stays untitled, the log has a line,
  the job message ends with "skipped: title (...)" and no error toast appears; the other steps go on.

## First-run introduction

A four-step card (welcome, record, people and speakers, projects and AI) in the `#intro` modal
`<dialog>` (`INTRO`, `showIntro` in app.js; `.intro*` in style.css). `init` opens it when
`settings.onboarded` is not true, so a settings file from before the feature shows it once too.
Skip, Esc, the close event and "Get started" all end it and save `onboarded: true` (best effort: a
failed save only closes it). Settings > About > "Show introduction" leaves Settings and opens it
again without touching the flag. Dots, Back/Next and the arrow keys move between steps; the last
step has "Open Settings" for Claude status and glossary. A step may name controls to outline
(`spot`: `#btn-rec`, `#btn-people`, `#empty-new` / `#btn-addmenu`); the first one that is on
screen gets `.intro-spot` (pulsing ring) and the card moves to the opposite half of the window.
On the very first start there is no project yet, so the dock is hidden and only step 4 outlines
something; steps without a visible control are plain cards.

## Design (second pass)

- Calm, flat surfaces in neutral warm greys (dark and light themes, optional transparency):
  regions are separated by 1px low-contrast hairlines, not boxes or shadows. The app runs edge to
  edge (no padding around the panels, no DWM window border). Settings, People, Summary and To-do
  are lists between hairlines; inputs and secondary buttons are 1px outlined, radius 6px; menus,
  dialogs and toasts 8px with a soft shadow. The dock is a flush bar with a top hairline.
- Accent is used sparingly: selected-row marker, focus ring, primary and Record buttons (flat
  `#c8470f`, white text), the live dot and the dock's top line while recording.
- Speaker colours: eight clearly different hues (`--spk-1..8`, tuned per theme), handed out per
  meeting in order of first appearance, so two speakers in one meeting never share a colour;
  unnamed/"?" speakers are neutral grey (`--spk-0`). The People list colours by list index.
- Fonts: system UI stack; `--display` (Segoe UI Variable Display / SF Pro Display) for titles,
  `--sans` (the Text cut) for the rest; mono only for model names. Design tokens live at the
  top of `style.css`: four text levels (`--text`, `--body`, `--dim`, `--faint`, plus `--ghost` for
  times/counts), radii 6/8, a 4px spacing grid.
  The header is a quiet breadcrumb (project name); the meeting title (22px) is the page's hero. Icons are stroked 24x24 paths in `ICONS` (app.js), built as SVG nodes.
- Projects are labels, subfolders are folders. A project groups meetings and may be linked to a folder
  (a shortcut, optional); a subfolder points at any folder on disk, and meetings saved in it are written
  there. A meeting in a project without a subfolder is kept in Steno (no folder on disk) until it is
  saved somewhere.
  - New project (`+` in the Projects header, or the empty screen): one dialog, Name plus an optional
    "Link a folder". `modal()` (app.js) is the dialog shell: `submit(values)` may throw and the message
    shows inline while the dialog stays open and keeps what was typed (`formModal` takes the same
    `submit`); `folderField()` is the picker field (a text field in a plain browser). A new project is
    selected and its ready screen offers a big "Add subfolder".
  - Add subfolder (folder-plus on a project row, the menu, the ready screen): "Choose existing folder"
    (default; the name is prefilled from the folder, editable) or "Create new folder" (name plus a
    location); the chosen path is shown. A subfolder whose folder is gone shows a warning icon (tooltip:
    the path and "use Change folder..."); recording into it falls back to Steno's storage and the
    recorder `notice` is shown once as a toast.
  - Menus (`projectItems`, `subfolderItems`, `inboxItems`, `meetingItems`): right-click on a row, the
    hover `...` button on the row (always shown on the open project), and the `...` in the header (the
    open project) all show the same items. Project: New subfolder, Rename, Link folder / Change linked
    folder / Unlink folder, Open in File Explorer (when linked), Archive, Delete. Subfolder: Record
    here, Open in File Explorer, Rename, Change folder, Remove. `+` (new meeting) and the folder-plus
    (new subfolder) stay as visible row buttons. Menus close on Escape or an outside click, stay inside
    the window, and move with the arrow keys.
  - Delete (project) and Remove (subfolder): by default only Steno forgets it (files stay; a project's
    meetings go to the Inbox, a subfolder's meetings stay in the project); the checkbox "Also delete all
    N meetings" turns the dialog red and deletes them for good.
  - Archive: an archived project leaves the list and sits under a collapsed "Archived (n)" row at the
    bottom of the sidebar (Restore, Delete). Nothing can be recorded or dropped into it.
  - Save to... (button next to Summary/To-do on a meeting without a folder, not while recording): a
    list of the subfolders of all non-archived projects (missing ones disabled), or an existing meeting
    folder (`POST /api/meetings/<id>/save`).
- Existing folder (dock button next to the subfolder, desktop app only): pick a meeting folder made
  by hand before the meeting (agenda, notes). The picker opens in the chosen subfolder. The folder
  must lie directly in `Steno/` or a subfolder's folder, must not be a meeting already and must
  not have its own `transcript.md`/`summary.md`/`todo.md`. Steno's files go next to the user's;
  the button then shows the folder name (click: choose another or use a new folder), the title
  field shows the folder's title, and the choice is per meeting. Without the button, a folder that
  already has the name `YYYY-MM-DD title` (and is no meeting yet) is used instead of a `(2)` copy.
- Meeting dates in the sidebar are relative (`relDate` in app.js): Today, Yesterday, weekday
  (2-6 days), Last week, 2/3 weeks ago, Last month, month name, "March 2025" for older years. The
  row's tooltip has the exact date and time. The labels are repainted when the day changes (timer
  at midnight, window focus, `visibilitychange`: `watchDay`). Headers and dialogs keep the full date.
- Sidebar tree: under a project its subfolders come first (folder icon, chevron, name, `+`, `...`;
  tooltip = its folder; folded state in `steno-folded`), their meetings one level deeper (16 px per
  level); meetings in the project itself sit on the subfolders' level, after them, with no icon. There
  is no "No type" group. A draft "New meeting" row appears where the meeting will go. The dock gets a
  subfolder menu ("No subfolder" = kept in Steno; chosen with `+` or the menu, else the open meeting's
  subfolder, else the last used, `steno-type-<project>`); the header reads "Project > Subfolder".
  Move... lists every non-archived project, subfolder and the Inbox / TBD.
- Inbox / TBD: always the last node of the sidebar, also when empty (label `INBOX_NAME`), with `+`
  to start a meeting there (`record/start` without a project). It holds the sessions that have no
  meeting folder.
- Open in File Explorer (desktop app only, via `Bridge.open_folder`): an item in the project,
  subfolder, Inbox / TBD and meeting menus (an inbox meeting opens its session folder in the data dir).
- Drag to move: press and hold a meeting row ~350 ms (pointer events; a click still opens it, moving
  more than 6 px before the hold ends cancels it). The row stays behind as a grey hole and a grey
  translucent copy of it (a clone of the row) follows the pointer. The place under it (nearest
  `[data-drop]` ancestor: project node = in the project without a subfolder, subfolder node, Inbox / TBD) lights up when
  the meeting is not already there, and its meetings slide apart (a `.drop-gap` spacer, 150 ms
  height transition) to open a gap where the meeting's date puts it (`gapPlace`: newest first, rows
  carry `data-ts`); leaving the place closes the gap. Hovering a closed project or subfolder for
  0.7 s opens it (only for this drag: restored on cancel); the sidebar scrolls near its top/bottom
  edge. Release: the copy settles into the gap, then the meeting and its folder move
  (`POST /api/meetings/<id>/move`, same as Move...). Escape or a release elsewhere cancels: the copy
  flies back to the hole. `prefers-reduced-motion`: no animation, same result. A recording meeting
  cannot be picked up.
- Moving to the inbox (`projects.move_to_inbox`): sessions always live in the data dir, so only
  Steno's files leave the meeting folder (marker, Steno's `.gitignore`, `transcript.md`,
  `summary.md`/`todo.md` identical to the session's); the folder goes when nothing else is left,
  otherwise (own notes, a hand-edited summary) it stays where it is. A meeting recorded into the
  user's own folder (`"own_folder": true` in the marker) keeps that folder's name on rename and
  move. The session link is rewritten last to `{"title"}` only, so the id stays resolvable.
  Moving back creates a fresh folder (`2026-11-20 Title (2)` on a name clash).
- Layout: sidebar tree: each project (and the Inbox) folds open to its meetings, newest
  first (6, then "Show all"); `+` on a project opens a "New meeting" screen in it. The main
  area shows one meeting at a time (header with the project name, running-job chip, ⋯ menu;
  then the meeting: title, Summary/To-do/Clean up buttons, summary/to-do cards, transcript)
  and the recording dock at the bottom (title, audio-source menu, Record; while recording:
  timer, level bars, speaker/status, Pause, Stop). Pressing Record opens the new meeting as
  soon as it is listed. Only Rename and Move sit in a meeting's ⋯ menu (owner's wish: main
  actions stay in sight, not in submenus).
  Open/closed projects are remembered in `localStorage` (`steno-expanded`). Hovering a
  meeting in the sidebar shows ⋯ (Open in File Explorer, Copy transcript, Rename, Move, Archive,
  Delete); archived meetings sit under "Archived (N)" at the end of the project.
- Sidebar width: drag its right edge (190-460 px); dragging past ~120 px hides it, the
  header's menu button, a drag from the left edge, double-click on the edge or Ctrl+B bring
  it back (`steno-side-w`, `steno-side-hidden` in `localStorage`).
- Pinned meeting head: title/date row, the action buttons and the participant row form one block
  (`.mstick`, `position: sticky` inside the meeting section; the feed (`#feed`) is the scroller and
  shows one meeting at a time). It stays at the top while the transcript scrolls, with an opaque
  fill (`--stick`: the solid surface colour, also with transparency on) and a hairline below it
  while it covers lines (`.stuck`, set in `onScroll`). Its padding-top is the gap above the title:
  a negative `top` leaves only 10 px of it visible when pinned. Job progress, summary/to-do cards
  and the transcript heading scroll away; "jump to latest" and `scrollToEnd` need no offset.
- Participants (`.mpeople`, `peopleOf` / `updatePeople` / `fitPeople` in app.js): one chip per
  speaker, grouped by the name the lines show and ordered by first appearance, so the dot colour is
  the same `speakerColor` as the transcript rows. Text "Name · lines" (unnamed: "Speaker 3 · 5").
  Counts come from `m.detail.segments`, so they follow `appendSegment` live and every rebuild
  (`refreshMeeting` after finalize or a rename). A chip opens the same "Who is this?" menu as the
  name in the transcript (`openReassign`, default scope "all"); every named speaker is a button
  (`canReassign`). Chips that do not fit are folded into a
  "+N" chip (one line when the row is narrower than 520 px, else two) that expands to all and then
  reads "Less"; measured by a `ResizeObserver` on the row.
  The pinned head (`.mstick`: title, date, actions, people) is compact in a narrow main panel
  (`@container main (max-width: 480px)`): about 130 px at a 420 px window instead of about 190 px
  (two rows of actions). The actions stay visible as one row of icon-only buttons (`.act .lbl` is
  hidden, the label is the `aria-label`, the tooltip says what the button does) that scrolls sideways
  if more of them are added; smaller title, paddings and gaps; the chips are one line with "+N".
  The row has two parts: `.mp-chips` (the folding chips) and `.mp-fixed` (never folded). Beyond
  the speakers it shows the people chosen for the meeting (`participants` in the session
  payload) who have not spoken as dimmed chips with 0 lines and a small x that takes them out
  (`.pchip.waiting`); a speaker who is not named yet ("Speaker 3") is a dashed chip with a
  hollow dot and a "?" (`.pchip.unknown`, still a button for the namer); "3 of 4" (heard
  speakers of the expected number, only when a number is set) and "+ Add" sit in
  `.mp-fixed`. Both open the Add menu (people not in the meeting yet, "New person" name field,
  and the segmented count control). Adding the first entry to an "everybody" list also puts in the
  people already recognised in the meeting (done by the server, `_recognised_people`), otherwise
  they would stop matching. Guests that no speaker carries the name of yet are dashed waiting chips
  with a "guest" tag and an x; once a speaker is named after them the chip is that speaker's. The
  row shows while recording even before the first line. The "Who is this?" menu (`openReassign`)
  lists the people and guests chosen for the meeting first, then names already on other lines, then
  the rest of People; a typed name that equals somebody in People is that person, any other name is
  a guest (the voice can be saved after the meeting, see "Reassign speakers").
- Settings has an X (top right, `#settings-close`) and Esc closes it (in a text field the first
  Esc only leaves the field); both go back to where it was opened from (`S.back`: the project and
  meeting with the scroll position, or the People list).
- Copy buttons (clipboard, text only): on the Summary and To-do cards and the Transcript
  heading; the transcript is copied as "Speaker (mm:ss)" turns.
- Claude calls run without a console window (`llm.no_window()`: `CREATE_NO_WINDOW`).
- Narrow windows (split screen): at <= 760 px the sidebar becomes a slide-in drawer (menu
  button in the header); at <= 520 px the dock drops labels and avatars hide. Window
  `min_size` is 340x480.
- Motion: short CSS transitions/keyframes (new lines fade up, revised lines flash, dock
  swaps state, menus/toasts/dialogs pop, job progress bar). `prefers-reduced-motion` turns
  them off. No animation libraries: the CSP and offline rule allow only the three own files.
- Looks (Settings > Appearance, `settings.json` `theme` = system | dark | light, `transparent`):
  `html.light` swaps the colour tokens; `html.solid` makes panels opaque. The window backdrop is
  Mica (the wallpaper, smoothly blurred; Acrylic showed the windows behind as blocks), light or
  dark via `Bridge.set_look`; "system" follows Windows' app mode (`prefers-color-scheme`).
- Glass: panels are ~60-75 % opaque so a light wallpaper does not wash them out; in-page
  `backdrop-filter` is off in the desktop window (`html.glass`), where it does nothing and WebView2
  could paint white patches.
- Own title bar in the desktop window (`html.custom-frame`): window buttons top right, the header
  and brand row are drag regions; in a normal browser none of this shows. The header is fixed at
  48 px (the window buttons 46x47, the 1px hairline stays visible below them) at every width, so
  the header's controls (⋯, job chip) and the buttons share one centre line.
- Files in a meeting folder can be locked by another program for a moment (Explorer preview,
  OneDrive, an editor: `PermissionError`, WinError 32). `projects.sync` retries the atomic write a
  few times (50/100/200 ms) and otherwise skips that round with a debug log; the next sync (every
  2 s while recording, and at the end) writes it.

## Not done yet (owner's list)

- Design pass from the owner's feedback.
- Swedish UI language; Mac/Linux; installer and first-run setup; global hotkey.
- Noticing a project folder moved outside the app.
- Moving a meeting recorded into an existing folder moves the whole folder, the user's files too.
- A meeting folder's `summary.md`/`todo.md` that Steno wrote before this was added (no hash on record)
  and that differ from the session's copy count as the user's: the next summary/to-do run keeps them and
  puts a `(Steno ...)` copy next to them once. Delete the old file to get Steno's version in its place.
- The UI shows Steno's version of the summary/to-do (the session's copy), not the user's file in the
  meeting folder.
- No SHA-256 is pinned for the segmentation archive yet (`segmentation.SEG_SHA256`, see Model
  downloads); an already downloaded model file is never re-checked.

## Testing

`tests/test_ui.py` (server, API, recorder with a fake engine, participants API), `tests/test_reassign.py` (the correction layer, `reassign` API for live and final transcripts, offered voices, releasing a wrong match in the tracker), `tests/test_participants.py`, `tests/test_guests.py` (guests: live assignment, pending voices, API) and `tests/test_speakers.py` (participant list in live matching, finalize), `tests/test_projects.py` (meeting folders, moves between subfolders/projects/inbox, `folder_to_open`),
`tests/test_doc_sync.py` (summary/to-do files the user edited), `tests/test_downloads.py` (checksums, pinned revisions), `tests/test_silent_excepts.py`, `tests/test_settings.py` (also `onboarded`), `tests/test_shortcuts.py`, `tests/test_ai_status.py` (Claude status, login, readable CLI errors, automatic title). For a manual run against an empty data
dir: set `STENO_DATA_DIR` to a temp folder (link its `models/` to the real models folder) and
start `steno ui --no-browser` or `steno app`.
