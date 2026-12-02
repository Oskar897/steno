# Steno

Local, private meeting transcription for Swedish and English, with speaker recognition, built
to work alongside [Claude Code](https://claude.com/claude-code). Steno records your microphone
and the system audio (Teams, Meet, Discord), writes a live transcript that improves while you
talk, tells the speakers apart by voice, and afterwards can clean up the text, summarise the
meeting and extract the to-dos. It is a desktop app (`steno app`) on top of a command line.

> **Status:** early development. Windows 11 only for now. CPU only, no GPU needed.

## Principles

- **Local first.** Audio, transcription and voice recognition run on your machine. Only
  transcript *text* leaves it, and only for the optional AI features (clean-up, summary, to-do,
  automatic title, `finalize --llm-fix`), through the Claude Code CLI with your own login.
  Audio and voiceprints are never sent anywhere. Automatic titles are on by default and can be
  turned off in Settings; the other AI steps run when you ask (or when you turn them on).
- **Private by default.** Recordings, transcripts and voice profiles live in your user data
  folder (`%USERPROFILE%\.steno`), never in this repository. Voice profiles and per-meeting
  voice data are encrypted with Windows DPAPI (current user). Raw audio is only kept when you
  switch *Keep audio* on.
- **Consent.** Voiceprints are biometric personal data (GDPR). Tell everyone in the meeting
  that it is recorded and transcribed, and only enrol people who agreed. A profile only learns
  from a meeting after you confirm it.
- **Free and open source.** MIT licensed; free and open-source dependencies only.

## Requirements

- Windows 11 (the desktop window uses WebView2; recording uses WASAPI loopback).
- Python 3.12 and [uv](https://docs.astral.sh/uv/).
- Optional, for the AI features: the
  [Claude Code](https://claude.com/claude-code) CLI, logged in. Steno never needs an API key.
- Developed and measured on an i5-1235U with 16 GB RAM. Models are downloaded on first use
  (see below); the long-form model alone is about 1.5 GB of disk. Other RAM and disk figures
  are not documented.

## Install and first run

```powershell
git clone <this repository> ; cd <repository folder>
uv sync --extra audio --extra asr --extra speakers --extra app
uv run steno app
```

`uv run steno install-shortcuts` adds Steno to the Start menu and the desktop (the app then
opens without a console; errors go to `%USERPROFILE%\.steno\logs\app.log`).

Models are not bundled and there is no separate download step: each is fetched the first time
something needs it, into `%USERPROFILE%\.steno\models`, so the first recording is slow.

| Model | Used for | Size |
|---|---|---|
| `KBLab/kb-whisper-small` | live draft (`[asr] model`) | Hugging Face download |
| `KBLab/kb-whisper-medium` | text refined while recording and long-form finalize (`[refine] model`, `[post] asr_model`) | about 1.5 GB |
| `Systran/faster-whisper-small` | live text of English / Auto meetings (`[asr] english_model`), also language detection | about 0.5 GB, only fetched when you use En or Auto |
| `Systran/faster-whisper-medium` | refine and finalize of English / Auto meetings (`[refine] english_model`, `[post] english_model`) | about 1.5 GB, same |
| CAM++ speaker embeddings | voice recognition | about 28 MB (sherpa-onnx releases) |
| pyannote segmentation 3.0 | speaker turns during the meeting | about 6 MB (sherpa-onnx releases) |

Downloads are verified: the speaker model against a pinned SHA-256, the Whisper models by Hugging Face's
own checks at a pinned commit (details in `docs/app.md`, "Model downloads").

Run `uv run steno devices` to see which audio devices Steno will use.

## Using the app

- **Record.** Pick a project and optional subfolder in the sidebar, type a title (or leave it
  and let Steno name it afterwards), press Record. The dock has toggles for microphone, system
  audio and Keep audio. A small always-on-top strip with timer, Pause and Stop appears when
  Steno is not in front (hidden from screen sharing; Settings turns it off).
- **Language.** `Sv | En | Auto` next to the record controls, before and during a recording.
  *Sv* (default) uses the Swedish model, which also copes with English words inside Swedish
  sentences. *En* uses an English-capable Whisper for the whole meeting. *Auto* is for meetings
  where whole stretches change language: each stretch is detected and heard by the matching
  model. You can switch while recording; the other model loads in the background (a few
  seconds) and each part of the meeting is transcribed in the language that was chosen then.
  Settings > *Show live text* off hides the rough draft lines while recording: only text the
  refinement has already corrected is shown, a little behind, with a "Listening" note (handy when
  sharing your screen).
- **Stopping.** After Stop the last speech is transcribed again with the main (medium) model
  with no time limit, so a long meeting can take a minute or more: the dock shows "Finishing
  transcript..." with progress. This keeps the finished text from falling back to the live draft.
- **People.** The meeting head stays pinned at the top with a chip per participant. Before or
  during a recording, the dock's People menu lets you tick who is there and set the expected
  number of speakers. Voice matching then only considers those people, and the speaker count is
  fixed for clustering. Choosing nobody means everybody enrolled can be matched. Add people
  (*Add person* / *Add voice*) from the People view: a short voice sample from the microphone.
- **Projects and subfolders.** A project is a label that groups meetings; it can optionally be
  linked to a folder. A subfolder is any folder on disk (a Drive or OneDrive folder works), and
  each meeting recorded there gets a readable folder `<subfolder>/<YYYY-MM-DD title>/` with
  `transcript.md` (kept current while recording) and, once made, `summary.md` and `todo.md`.
  A meeting without a subfolder stays in Steno's own storage until you choose *Save to...*
  (any subfolder, or an existing meeting folder you made by hand). Projects can be archived;
  meetings can be moved by drag and drop, renamed and archived. Deleting a project or
  subfolder only makes Steno forget it unless you tick the box to delete its meetings.
- **After the meeting.** Finalize runs automatically (seconds): final speakers and text. Then
  with the buttons on the meeting:
  - *Clean up*: Claude fixes misheard words, English terms spelled the Swedish way,
    punctuation and casing. It never paraphrases or drops content; the original is untouched.
  - *Summary* and *To-do*: overview, decisions and open questions; explicit commitments only,
    each backed by a quote that occurs word for word in the transcript. They run the clean-up
    first if it is missing, and read the meeting context (date, title, speakers and your
    glossary).
  - *Auto title* names an untitled meeting from its text.
  - Unnamed speakers can be named; the name can be saved as a voice profile.
  - If voices were recognised, a notice asks "Update voice profiles from this meeting?" per
    person. Nothing is learned until you confirm.
  - Settings: run clean-up, summary and to-do automatically after each recording (off by
    default), a glossary of your own terms (used as the right spelling by the clean-up and in
    the context of summary and to-do), colour palette and size.

The sidebar shows whether Claude Code is installed and logged in; AI buttons are dimmed
otherwise, and the rest of the app works as before. How the app is built:
[docs/app.md](docs/app.md).

## How it works

1. **Live draft.** Mic and system audio are cut into utterances (VAD) and transcribed one at a
   time with the small model: a draft after a few seconds. Mic speech that is only the remote
   side leaking into the microphone is dropped (echo gate).
2. **Refinement while you record.** A background worker re-decodes the last minutes as
   long-form audio with the medium model about every 25 s of speech and replaces the draft text
   (revisions are appended, the live file is never rewritten). If it falls behind during the
   meeting it switches to the small model; at Stop whatever is left (also speech it skipped) is
   redone with the medium model, however long that takes. The same worker runs the accurate
   speaker analysis (pyannote segmentation + CAM++).
3. **Finalize.** Seconds after you stop: final text and speakers in `final.jsonl` / `final.md`.
   Optional slower modes need kept audio (`--thorough`, `--asr-mode longform`).
4. **AI steps.** Clean-up and automatic title use `[llm] model` (Haiku); summary and to-do use
   `[llm] summary_model` (Sonnet) and run the clean-up first. The CLI runs in an empty temporary
   directory with all tools disabled and your own CLAUDE.md, hooks and MCP servers excluded.

Measured on that laptop: the refined text of a 172 s Swedish + English test with several
language switches had about 6 % WER with the medium model; stopping takes as long as the
last windows need (typically tens of seconds, more if refinement was far behind). Speaker accuracy depends heavily on the room and microphone
(see limitations). Benchmark scripts are in [scripts/](scripts/README.md).

## Command line

Every command that takes a session accepts `latest` (default) or a session id.

```powershell
uv run steno app                     # the desktop app
uv run steno ui                      # the same UI in your browser (--no-browser, --port N)
uv run steno devices                 # list audio devices
uv run steno record                  # record and print the live transcript (--keep-audio, --no-mic, --no-loopback)
uv run steno transcribe-file a.wav   # transcribe an audio file into a new session
uv run steno sessions                # list recorded sessions
uv run steno show                    # print a transcript (--final for the finalized one)
uv run steno new                     # only the text that is new since you last asked
uv run steno new --since start       # stateless variant, see below
uv run steno enroll Alice            # record your voice (--seconds 40) into a profile
uv run steno name latest S2 Bob      # name a speaker and learn the voice
uv run steno people list             # also: delete <name>, rename <old> <new>
uv run steno refine                  # re-cluster a session offline (--speakers N)
uv run steno finalize                # final text and speakers (--speakers N, --thorough, --asr-mode ..., --llm-fix)
uv run steno clean                   # Claude cleans up the text (--dry-run: show edits, write nothing)
uv run steno summary                 # summary.md
uv run steno todo                    # todo.md / todo.json (--person NAME)
uv run steno install-shortcuts       # Start menu and desktop shortcuts
```

Global options: `-v` for debug logging, `--config PATH` for another `config.toml`.

### From Claude Code

`steno new --since TOKEN` is a stateless "what is new" for Claude Code: the position travels in
a token (`session:last_seq:last_rev`) printed after `next:`, so nothing is stored and several
conversations can follow the same meeting.

```powershell
uv tool install --editable <path-to-this-repo>     # makes `steno` callable from any folder
steno new --since start                            # header + the whole meeting, ends with  next: <token>
steno new --since <token>                          # only what was said since, plus "Corrections"
```

Inside a folder that belongs to a project subfolder, "latest" is that subfolder's project's
latest meeting; `--project PATH` and `--session ID` choose explicitly. A finished meeting that
has `summary.md` / `todo.md` points to them first. This repository also has the slash commands
`/sammanfatta`, `/todo` and `/nytt` (`.claude/commands`). Formats: [docs/formats.md](docs/formats.md).

## Configuration

Every setting is optional. Steno reads the first `config.toml` it finds:
`%USERPROFILE%\.steno\config.toml`, then `config.toml` in the repository root (development
checkouts; git-ignored), or the file given with `--config`. Copy
[config.example.toml](config.example.toml), which lists every key with its default. The most
useful ones:

| Key | Default | What |
|---|---|---|
| `[asr] language` | `"sv"` | default meeting language `"sv"`, `"en"` or `"auto"` (the dock chooses per meeting) |
| `[asr] model` / `english_model` | kb-whisper-small / faster-whisper-small | live draft model for Swedish / English |
| `[refine] model` / `english_model` | kb-whisper-medium / faster-whisper-medium | text refined while recording, Swedish / English |
| `[refine] stop_budget_s` | `0` | at Stop: `0` = refine the rest with the main model however long it takes; `> 0` = fall back to the small model beyond that many seconds |
| `[post] english_model` | faster-whisper-medium | long-form finalize of English time ranges |
| `[post] asr_mode` | `"refined"` | finalize text: `refined`, `longform`, `selective`, `off` |
| `[post] auto` | `false` | `steno record` runs finalize when it stops (the app has its own setting) |
| `[profiles] update` | `"ask"` | `ask` (confirm after the meeting), `auto`, `off` |
| `[llm] model` | `"haiku"` | clean-up, `--llm-fix`, automatic title |
| `[llm] summary_model` | `"sonnet"` | summary and to-do |
| `[llm] language` | `"sv"` | language of summary and to-do; `"auto"` = the meeting's language |
| `[speakers] enabled` | `true` | speaker recognition on/off |

App preferences (automatic steps, glossary, palette, mini strip, show live text) are in Settings and stored in
`%USERPROFILE%\.steno\settings.json`. The speaker thresholds are uncalibrated defaults: tune
them on your own microphone and rooms.

## Where data lives

Everything below is user data and never belongs in a git repository.

- `%USERPROFILE%\.steno\sessions\<id>\` : the transcript (append-only JSONL), revisions, final
  and clean transcripts, encrypted voice data, optional kept audio.
- `%USERPROFILE%\.steno\profiles` and `models`, `projects.json`, `settings.json`, `logs\`.
- Your subfolders: the meeting folders the app writes (`transcript.md`, `summary.md`,
  `todo.md`), wherever you pointed the subfolder.
- Set `STENO_DATA_DIR` to use another data folder.

## Known limitations

- Windows 11 only; no Mac or Linux version yet. No installer (run from a checkout), no
  Swedish interface, no global record hotkey.
- Large meetings with many speakers and a far-away microphone work poorly: on far-field test
  recordings the speaker error rate stays around 18-30 %.
- A wrong expected speaker count over-splits (or merges) speakers; leave it unset when unsure.
  A quiet participant with a few short words can be missed.
- Lone English sentences inside Swedish speech may still be written as Swedish (language is
  chosen per 30 s chunk). Auto and switching are per stretch, not per word, and the first switch
  to a language needs its model loaded (a few seconds; the English models are a separate
  download).
- A `summary.md` or `todo.md` you edit in a meeting folder is kept: the next run saves Steno's
  new version next to it as `summary (Steno <date time>).md` and says so.
- First-run walkthrough, Mac/Linux and a packaged installer are on the later list.

## Development

```powershell
uv sync --all-extras
git config core.hooksPath .githooks   # enable the public-repo privacy guard
uv run ruff check .
uv run pytest
```

This is a public repository: never commit audio, transcripts, voiceprints, models, `.env`,
`config.toml`, personal names, e-mail addresses or absolute user paths, and never bypass the
pre-commit hook (`--no-verify`). Tests use synthetic audio and fake names only. Python 3.12,
src layout (`src/steno`), code and comments in English. File formats:
[docs/formats.md](docs/formats.md); app internals: [docs/app.md](docs/app.md).

## License

[MIT](LICENSE)
