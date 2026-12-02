"""summary.md / todo.md in a meeting folder: text the user wrote is never replaced."""

from __future__ import annotations

import json
from pathlib import Path

from steno import projects

from .test_ui import LINES, make_session, make_ui, wait_for

__all__ = ["make_ui"]  # fixture re-export


def meeting(tmp_path):
    p = projects.add_project(tmp_path, name="Club", create=True)
    p = projects.set_types(p.id, [{"name": "Board"}])
    w = make_session("2026-11-20T10:00:00", LINES)
    return w.dir, projects.create_meeting(p, w.dir, "Budget", "Board")


def steno_says(session_dir: Path, text: str, name: str = "summary.md") -> None:
    (session_dir / name).write_text(text, encoding="utf-8")


def sync(session_dir: Path, **kw) -> list[str]:
    notes: list[str] = []
    projects.sync(session_dir, aside=True, notes=notes, **kw)
    return notes


def asides(folder: Path, name: str = "summary") -> list[Path]:
    return sorted(folder.glob(f"{name} (Steno *).md"))


def test_steno_replaces_its_own_unedited_copy(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    assert sync(d) == []
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "# One\n"
    steno_says(d, "# Two\n")
    assert sync(d) == []
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "# Two\n"
    assert asides(m.folder) == []
    record = json.loads((d / projects.SYNCED_NAME).read_text(encoding="utf-8"))
    assert set(record["summary.md"]) == {"written"}  # hashes only, no text or paths


def test_an_edited_file_is_kept_and_the_new_version_goes_next_to_it(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    sync(d)
    (m.folder / "summary.md").write_text("# One\nMy own addition\n", encoding="utf-8")
    steno_says(d, "# Two\n")
    notes = sync(d)
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "# One\nMy own addition\n"
    [copy] = asides(m.folder)
    assert copy.read_text(encoding="utf-8") == "# Two\n"
    assert len(notes) == 1 and "has your changes" in notes[0] and copy.name in notes[0]


def test_the_same_version_is_put_aside_once_only(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    sync(d)
    (m.folder / "summary.md").write_text("mine\n", encoding="utf-8")
    steno_says(d, "# Two\n")
    assert sync(d)
    assert sync(d) == [] and sync(d, recording=False) == []  # e.g. a rename or finalize later
    assert len(asides(m.folder)) == 1
    steno_says(d, "# Three\n")
    assert sync(d) and len(asides(m.folder)) == 2  # a new version: a new copy
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "mine\n"


def test_a_file_the_user_made_before_steno_wrote_one_is_kept(tmp_path):
    d, m = meeting(tmp_path)
    (m.folder / "todo.md").write_text("- buy chairs\n", encoding="utf-8")
    steno_says(d, "# To-do\n- ask the board\n", "todo.md")
    notes = sync(d)
    assert (m.folder / "todo.md").read_text(encoding="utf-8") == "- buy chairs\n"
    [copy] = asides(m.folder, "todo")
    assert "ask the board" in copy.read_text(encoding="utf-8")
    assert "was there already" in notes[0]


def test_runs_that_make_no_document_do_not_put_anything_aside(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    sync(d)
    (m.folder / "summary.md").write_text("mine\n", encoding="utf-8")
    steno_says(d, "# Two\n")
    projects.sync(d)  # a rename, a finalize, the end of a recording: aside is off
    assert asides(m.folder) == [] and (m.folder / "summary.md").read_text() == "mine\n"
    assert sync(d)  # the summary run itself
    assert len(asides(m.folder)) == 1


def test_a_deleted_copy_is_written_again(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    sync(d)
    (m.folder / "summary.md").unlink()
    sync(d)
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "# One\n"


def test_an_unlocked_edit_that_equals_the_new_text_is_not_a_conflict(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    sync(d)
    (m.folder / "summary.md").write_text("# Two\n", encoding="utf-8")
    steno_says(d, "# Two\n")
    assert sync(d) == [] and asides(m.folder) == []


def test_two_documents_are_tracked_separately(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# S1\n")
    steno_says(d, "# T1\n", "todo.md")
    sync(d)
    (m.folder / "todo.md").write_text("my list\n", encoding="utf-8")
    steno_says(d, "# S2\n")
    steno_says(d, "# T2\n", "todo.md")
    notes = sync(d)
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "# S2\n"
    assert (m.folder / "todo.md").read_text(encoding="utf-8") == "my list\n"
    assert len(notes) == 1 and "todo.md" in notes[0]


def test_deleting_the_meeting_removes_steno_copies_but_not_the_users_file(tmp_path):
    d, m = meeting(tmp_path)
    steno_says(d, "# One\n")
    sync(d)
    (m.folder / "summary.md").write_text("mine\n", encoding="utf-8")
    steno_says(d, "# Two\n")
    sync(d)
    [copy] = asides(m.folder)
    copy2_text = "I changed this copy too\n"
    steno_says(d, "# Three\n")
    sync(d)
    second = [c for c in asides(m.folder) if c != copy][0]
    second.write_text(copy2_text, encoding="utf-8")  # the user edited an aside: it stays

    projects.delete_meeting(d)
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "mine\n"
    assert not copy.exists()
    assert second.read_text(encoding="utf-8") == copy2_text
    assert not (m.folder / "transcript.md").exists()


def test_job_message_tells_what_was_kept(make_ui, tmp_path):
    d, m = meeting(tmp_path)

    def summary(session_dir, params, progress):
        steno_says(session_dir, "# New\n")
        return "summary saved (final transcript)"

    _, c = make_ui(runners={"summary": summary})

    def run_job(seen):
        c.post(f"/api/sessions/{d.name}/jobs", {"kind": "summary"})
        return wait_for(lambda: next(
            (j for j in c.get("/api/jobs")[1]["jobs"]
             if j["id"] not in seen and j["state"] != "running"), None))

    first = run_job(set())
    assert first["state"] == "done" and first["message"] == "summary saved (final transcript)"
    (m.folder / "summary.md").write_text("# New\nedited by me\n", encoding="utf-8")
    second = run_job({first["id"]})
    assert second["state"] == "done"
    [copy] = asides(m.folder)
    assert second["message"] == (
        f"summary saved (final transcript); summary.md in the meeting folder has your "
        f"changes, so it was kept; Steno's new version is saved as {copy.name}")
    assert (m.folder / "summary.md").read_text(encoding="utf-8") == "# New\nedited by me\n"
