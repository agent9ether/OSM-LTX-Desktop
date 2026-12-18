"""OSM: loading one section of a skill or note, and the assistant's notes folder (an Obsidian vault works)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic_ai import ModelRetry

from handlers.assistant_skill_tools import LOCAL_WHOLE_LIMIT, WHOLE_LIMIT, part_of
from services.assistant_notes import BACKUP_DIR, BACKUPS_PER_NOTE, NoteError, NoteStore
from services.markdown_sections import sections
from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    call, request_body, saved_history, say, setup_agent, tool_return,
)

SKILLS = "/api/assistant/skills"
NOTES = "/api/assistant/notes-settings"

LONG = "# Guide\n\nOpening words.\n\n## 1. The shape\n\nShape text.\n\n## 2. Camera words that work\n\nCAMERA-TEXT pans.\n\n### Moves\n\nOne move.\n\n## 3. Sound\n\nSOUND-TEXT rain.\n"


def long_text(size: int) -> str:
    return LONG + "\n## Padding\n\n" + "x " * (size // 2)


def notes_root(test_state) -> Path:
    return test_state.config.app_data_dir / "assistant-notes"


def put(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def turn(client, provider, *responses, text="Write the next shot"):
    provider.responses.extend([*responses, say("Done.")])
    body = request_body(text)
    response = client.post("/api/assistant/turn", json=body)
    assert response.status_code == 200, response.text
    return body


def retries(test_state, run_id) -> str:
    return json.dumps([part for message in json.loads(saved_history(test_state, run_id))
                       for part in message.get("parts", []) if part.get("part_kind") == "retry-prompt"])


# 1
def test_a_short_text_comes_back_whole():
    """Bug: a short skill or note comes back as an outline, costing an extra call for nothing."""
    assert part_of(LONG, None, WHOLE_LIMIT, what="skill") == {"text": LONG}


# 2
def test_a_long_text_comes_back_as_its_opening_and_section_list():
    """Bug: a long text fills the context, or comes back without the sections to ask for."""
    loaded = part_of(long_text(WHOLE_LIMIT), None, WHOLE_LIMIT, what="skill")
    assert loaded["text"] == "# Guide\n\nOpening words."
    assert loaded["sections"] == ["1. The shape", "2. Camera words that work", "  Moves", "3. Sound", "Padding"]
    assert "CAMERA-TEXT" not in json.dumps(loaded)


# 3
@pytest.mark.parametrize("wanted", ["2. Camera words that work", "camera words that work", "camera", "2"])
def test_a_section_by_title_part_or_number_loads_only_that_section(wanted):
    """Bug: the wrong section loads, or the next sections come with it."""
    loaded = part_of(long_text(WHOLE_LIMIT), wanted, WHOLE_LIMIT, what="note")
    assert loaded["section"] == "2. Camera words that work"
    assert "CAMERA-TEXT" in loaded["text"] and "One move." in loaded["text"]
    assert "SOUND-TEXT" not in loaded["text"] and "Shape text" not in loaded["text"]


# 4
def test_a_missing_section_is_a_retry_that_lists_the_real_ones(client, test_state, setup_agent):
    """Bug: a misnamed section crashes the run instead of letting the model pick a real one."""
    provider, _ = setup_agent
    assert client.post(SKILLS, json={"name": "Guide", "description": "A guide.", "body": LONG}).status_code == 200
    body = turn(client, provider, call("use_skill", {"skill_id": "guide", "section": "lighting"}),
                call("use_skill", {"skill_id": "guide", "section": "sound"}))
    assert "2. Camera words that work" in retries(test_state, body["request_id"])
    assert "SOUND-TEXT" in tool_return(test_state, body["request_id"], "use_skill")["instructions"]


# 5
def test_a_hash_line_inside_a_code_block_is_not_a_heading():
    """Bug: a "# comment" in a code example splits the section and loses half of it."""
    text = "# Doc\n\nIntro.\n\n## Example\n\n```\n# not a heading\nprompt here\n```\n\nAfter the code.\n\n## Next\n\nNext text.\n"
    _, found = sections(text)
    assert [section.title for section in found] == ["Example", "Next"]
    assert "After the code." in found[0].text


# 6
def test_the_built_in_model_gets_an_outline_where_others_get_the_whole_skill(client, test_state, setup_agent):
    """Bug: the 16K built-in model loads a whole 4 KB skill, or the cloud model gets needless outlines."""
    provider, _ = setup_agent
    text = long_text(LOCAL_WHOLE_LIMIT + 500)
    assert client.post(SKILLS, json={"name": "Guide", "description": "A guide.", "body": text}).status_code == 200
    body = turn(client, provider, call("use_skill", {"skill_id": "guide"}))
    result = tool_return(test_state, body["request_id"], "use_skill")
    if test_state.state.app_settings.assistant_provider == "local":
        assert "sections" in result and "CAMERA-TEXT" not in result["instructions"]
    else:
        assert result["instructions"] == text.strip() and "sections" not in result


# 7
@pytest.mark.parametrize("path", ["../outside.md", "C:/outside.md", "Characters/../../outside.md", "link/outside.md"])
def test_a_note_path_cannot_reach_outside_the_folder(tmp_path, path):
    """Bug: the assistant reads or writes any file on the computer through a crafted path or a link."""
    root = tmp_path / "vault"
    root.mkdir()
    outside = put(tmp_path, "outside.md", "SECRET")
    try:
        os.symlink(tmp_path, root / "link", target_is_directory=True)
    except OSError:
        if path.startswith("link"):
            pytest.skip("Creating links needs Windows developer mode.")
    store = NoteStore(root)
    with pytest.raises(NoteError):
        store.read(path)
    with pytest.raises(NoteError):
        store.write(path, "changed", "replace")
    assert outside.read_text(encoding="utf-8") == "SECRET"


def test_a_leading_slash_means_the_top_of_the_notes_folder(tmp_path):
    """List item 7: "/Mara.md" is the vault's top folder, as in Obsidian, never the drive's root."""
    root = tmp_path / "vault"
    root.mkdir()
    assert NoteStore(root).write("/Mara.md", "Lead.", "replace")["path"] == "Mara.md"
    assert (root / "Mara.md").is_file()


# 8
def test_search_skips_obsidian_trash_and_backup_folders(tmp_path):
    """Bug: search returns Obsidian's settings, deleted notes or our own backups as if they were notes."""
    for rel in (".obsidian/workspace.md", ".trash/Old Mara.md", f"{BACKUP_DIR}/Mara.1.md"):
        put(tmp_path, rel, "Mara compass")
    put(tmp_path, "Characters/Mara.md", "Mara compass")
    assert [hit.path for hit in NoteStore(tmp_path).search("mara compass")] == ["Characters/Mara.md"]


# 9
def test_search_ranks_notes_with_every_word_first_and_shows_a_match(tmp_path):
    """Bug: a note that repeats one word beats the note with all of them, or the snippet shows no match."""
    put(tmp_path, "Places/Diner.md", "# Diner\n\n" + "Mara " * 30)
    put(tmp_path, "Characters/Mara.md", "# Mara\n\nLead.\n\n## Look\n\n" + "Filler line.\n" * 40 + "She wears a green field jacket.\n")
    first, second = NoteStore(tmp_path).search("mara jacket")
    assert (first.path, second.path) == ("Characters/Mara.md", "Places/Diner.md")
    assert "jacket" in first.snippet and first.section == "Look"


# 10
def test_a_bare_note_name_finds_the_note_and_two_with_one_name_are_refused(tmp_path):
    """Bug: [[Mara]]-style names fail, or one of two same-named notes is picked at random."""
    put(tmp_path, "Characters/Mara.md", "Lead.")
    store = NoteStore(tmp_path)
    assert store.read("mara")[0] == "Characters/Mara.md"
    put(tmp_path, "Old/Mara.md", "Draft.")
    with pytest.raises(NoteError, match="Several notes"):
        store.read("Mara")


# 11
def test_writing_keeps_the_text_outside_the_part_it_changes(tmp_path):
    """Bug: an append drops the note, or replacing one section drops the others."""
    note = put(tmp_path, "Mara.md", "# Mara\n\nIntro.\n\n## Look\n\nGreen jacket.\n\n## Episodes\n\nEp1: compass.\n")
    store = NoteStore(tmp_path)
    store.write("Mara", "Ep2: meets Jon.", "append")
    assert note.read_text(encoding="utf-8").endswith("Ep1: compass.\n\nEp2: meets Jon.\n")
    store.write("Mara", "Red coat.", "replace_section", "Look")
    text = note.read_text(encoding="utf-8")
    assert "## Look\n\nRed coat." in text and "Green jacket" not in text
    assert "Intro." in text and "Ep1: compass." in text and "Ep2: meets Jon." in text
    store.write("Mara", "# Mara\n\nRewritten.", "replace")
    assert note.read_text(encoding="utf-8") == "# Mara\n\nRewritten.\n"


# 12
def test_every_change_keeps_a_backup_and_only_the_last_ten(tmp_path):
    """Bug: a bad edit by the assistant cannot be undone, or backups pile up without end."""
    note = put(tmp_path, "Characters/Mara.md", "version 0")
    store = NoteStore(tmp_path)
    store.write("Characters/Mara.md", "version 1", "replace")
    backups = list((tmp_path / BACKUP_DIR / "Characters").glob("Mara.*.md"))
    assert [path.read_text(encoding="utf-8") for path in backups] == ["version 0"]
    for n in range(2, BACKUPS_PER_NOTE + 5):
        store.write("Characters/Mara.md", f"version {n}", "replace")
    backups = sorted((tmp_path / BACKUP_DIR / "Characters").glob("Mara.*.md"))
    assert len(backups) == BACKUPS_PER_NOTE
    assert backups[-1].read_text(encoding="utf-8").strip() == f"version {BACKUPS_PER_NOTE + 3}"
    assert note.read_text(encoding="utf-8") == f"version {BACKUPS_PER_NOTE + 4}\n"


# 13
def test_write_note_does_nothing_when_writing_is_off(client, test_state, setup_agent):
    """Bug: unticking "Let the assistant change notes" still lets it change them."""
    provider, _ = setup_agent
    note = put(notes_root(test_state), "Mara.md", "Original.")
    assert client.put(NOTES, json={"folder": "", "allow_write": False}).status_code == 200
    body = turn(client, provider, call("write_note", {"path": "Mara", "content": "Changed.", "mode": "replace"}))
    assert note.read_text(encoding="utf-8") == "Original."
    assert "not let the assistant change notes" in retries(test_state, body["request_id"])


# 14
def test_a_missing_folder_is_refused_and_no_folder_means_the_default(client, test_state, tmp_path):
    """Bug: a mistyped folder is saved and notes silently vanish, or the default folder is not used."""
    assert client.put(NOTES, json={"folder": str(tmp_path / "missing"), "allow_write": True}).status_code == 400
    response = client.get(NOTES).json()
    assert response["folder"] == "" and response["effective_folder"] == str(notes_root(test_state))
    assert test_state.state.app_settings.assistant_notes_folder == ""


# 15
def test_a_new_notes_folder_is_used_by_the_next_message(client, test_state, setup_agent, tmp_path):
    """Bug: the assistant keeps reading the old folder until OSM restarts."""
    provider, _ = setup_agent
    put(notes_root(test_state), "Mara.md", "OLD-FOLDER")
    vault = tmp_path / "vault"
    put(vault, "Mara.md", "NEW-VAULT")
    assert client.put(NOTES, json={"folder": str(vault), "allow_write": True}).status_code == 200
    body = turn(client, provider, call("read_note", {"path": "Mara"}))
    assert tool_return(test_state, body["request_id"], "read_note")["text"] == "NEW-VAULT"


# 16
def test_the_instructions_mention_notes_and_only_ask_for_writes_when_allowed(client, test_state, setup_agent):
    """Bug: the assistant never learns the notes exist, or is told to write notes it may not change."""
    provider, _ = setup_agent
    local = test_state.state.app_settings.assistant_provider == "local"
    put(notes_root(test_state), "Mara.md", "Lead.")
    turn(client, provider)
    assert "search_notes" in provider.instructions[-1]
    assert local or "add it with write_note" in provider.instructions[-1]
    assert client.put(NOTES, json={"folder": "", "allow_write": False}).status_code == 200
    turn(client, provider)
    assert "search_notes" in provider.instructions[-1]
    assert "add it with write_note" not in provider.instructions[-1]
    assert local or "You may not change notes" in provider.instructions[-1]


def test_model_retry_is_raised_for_a_missing_section_outside_a_run():
    """Helper check for list item 4: part_of raises ModelRetry (not KeyError) for an unknown section."""
    with pytest.raises(ModelRetry):
        part_of(LONG, "lighting", WHOLE_LIMIT, what="note")
