"""OSM: the assistant's skills: the skills folder, the /api/assistant/skills routes and use_skill."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from services.assistant_skills import BUILTIN_DIR, MAX_BODY, SkillStore, check, parse
from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    call, request_body, saved_history, say, setup_agent, tool_return,
)

SKILLS = "/api/assistant/skills"
PROJECT_A = "project-a"
PROJECT_B = "project-b"


def skill_body(name="Noir looks", description="Lighting and sound for noir shots.", body="Use hard side light.", **extra):
    return {"name": name, "description": description, "body": body, **extra}


def builtin_dir(tmp_path: Path, *ids: str) -> Path:
    folder = tmp_path / "builtins"
    folder.mkdir()
    for skill_id in ids:
        (folder / f"{skill_id}.md").write_text(
            f"---\nname: {skill_id}\ndescription: Built-in {skill_id}.\n---\nOriginal {skill_id} text.\n", encoding="utf-8")
    return folder


def skills_folder(test_state) -> Path:
    return test_state.config.app_data_dir / "assistant-skills"


def create(client, **fields) -> dict:
    response = client.post(SKILLS, json=skill_body(**fields))
    assert response.status_code == 200, response.text
    return response.json()


def turn(client, provider, *responses, text="Write the next shot", project_id=None):
    provider.responses.extend([*responses, say("Done.")])
    body = request_body(text)
    if project_id is not None:
        body["workspace"] = {"project_id": project_id, "project_name": "Show", "tab": "storyboard"}
    response = client.post("/api/assistant/turn", json=body)
    assert response.status_code == 200, response.text
    return body


def retries(test_state, run_id) -> str:
    return json.dumps([part for message in json.loads(saved_history(test_state, run_id))
                       for part in message.get("parts", []) if part.get("part_kind") == "retry-prompt"])


# 1
def test_a_saved_skill_comes_back_from_the_list_as_saved(client):
    """Bug: a field is lost or renamed between saving and listing (the on switch, the project, the text)."""
    saved = create(client, enabled=False, project=PROJECT_A, body="# Noir\n\nUse hard side light.\nNo neon.")
    [listed] = [skill for skill in client.get(SKILLS).json()["skills"] if skill["id"] == saved["id"]]
    assert listed == saved
    assert (listed["name"], listed["description"], listed["body"], listed["enabled"], listed["project"]) == (
        "Noir looks", "Lighting and sound for noir shots.", "# Noir\n\nUse hard side light.\nNo neon.", False, PROJECT_A)


# 2
def test_built_ins_are_copied_once_and_a_deleted_one_stays_deleted(tmp_path):
    """Bug: the built-ins never arrive, or every start copies back the ones the user deleted."""
    builtins = builtin_dir(tmp_path, "alpha", "beta")
    root = tmp_path / "skills"
    assert [skill.id for skill in SkillStore(root, builtins).all()] == ["alpha", "beta"]
    assert SkillStore(root, builtins).delete("alpha")
    assert [skill.id for skill in SkillStore(root, builtins).all()] == ["beta"]


# 3
def test_restore_brings_back_deleted_built_ins_and_keeps_edited_ones(tmp_path):
    """Bug: restore does nothing, or it overwrites a built-in the user changed."""
    builtins = builtin_dir(tmp_path, "alpha", "beta")
    store = SkillStore(tmp_path / "skills", builtins)
    store.delete("alpha")
    store.save("beta", name="Beta", description="My version.", body="Edited text.")
    assert store.restore_builtins() == ["alpha"]
    assert store.get("alpha").body == "Original alpha text."
    assert store.get("beta").body == "Edited text."


# 4
@pytest.mark.parametrize("text", ["No frontmatter at all.", "---\nname: [unclosed\n---\nBody.", "---\n- a list\n---\nBody."])
def test_a_broken_skill_file_is_listed_with_an_error_and_never_offered(client, test_state, text):
    """Bug: one bad file breaks the whole list, or a half-read skill reaches the assistant."""
    create(client, name="Good one")
    (skills_folder(test_state) / "broken.md").write_text(text, encoding="utf-8")
    response = client.get(SKILLS)
    assert response.status_code == 200, response.text
    by_id = {skill["id"]: skill for skill in response.json()["skills"]}
    assert by_id["broken"]["error"]
    assert not by_id["good-one"]["error"]
    store = SkillStore(skills_folder(test_state))
    assert "broken" not in [skill.id for skill in store.offered(None)]


# 5
@pytest.mark.parametrize("skill_id", ["..%2Fescape", "a..b", "UPPER", "with space", "-dash-first"])
def test_a_skill_id_that_could_leave_the_folder_is_refused(client, test_state, skill_id):
    """Bug: an id like ../escape reads, writes or deletes a file outside the skills folder."""
    outside = test_state.config.app_data_dir / "escape.md"
    outside.write_text("---\nname: x\ndescription: y\n---\nz", encoding="utf-8")
    assert client.put(f"{SKILLS}/{skill_id}", json=skill_body()).status_code in (400, 404)
    assert client.delete(f"{SKILLS}/{skill_id}").status_code in (400, 404)
    assert outside.read_text(encoding="utf-8").endswith("z")
    store = SkillStore(skills_folder(test_state))
    with pytest.raises(ValueError):
        store.get("../escape")


# 6
def test_instructions_over_the_size_limit_are_refused(client, test_state):
    """Bug: a huge skill is saved and then fills the model's context every time it is used."""
    response = client.post(SKILLS, json=skill_body(body="x" * (MAX_BODY + 1)))
    assert response.status_code == 400
    assert "characters" in response.text
    assert not [skill for skill in client.get(SKILLS).json()["skills"] if skill["name"] == "Noir looks"]


# 7
def test_the_instructions_list_skills_by_id_and_description_not_their_text(client, test_state, setup_agent):
    """Bug: every skill's full text goes into every request, or the assistant is never told skills exist."""
    provider, _ = setup_agent
    create(client, body="SECRET-BODY-TEXT follow these steps")
    turn(client, provider)
    instructions = provider.instructions[-1]
    assert "SECRET-BODY-TEXT" not in instructions
    # The built-in model's 16K context gets names only; the others get the description.
    local = test_state.state.app_settings.assistant_provider == "local"
    assert ("- noir-looks: Noir looks" if local else "- noir-looks: Lighting and sound for noir shots.") in instructions


# 8
def test_a_turned_off_skill_is_not_offered_and_use_skill_refuses_it(client, test_state, setup_agent):
    """Bug: switching a skill off hides it in the panel but the assistant still lists or loads it."""
    provider, _ = setup_agent
    create(client, enabled=False, body="SECRET-BODY-TEXT")
    body = turn(client, provider, call("use_skill", {"skill_id": "noir-looks"}))
    assert "- noir-looks:" not in provider.instructions[0]
    assert "SECRET-BODY-TEXT" not in saved_history(test_state, body["request_id"])
    assert "turned off" in retries(test_state, body["request_id"])


# 9
@pytest.mark.parametrize("open_project", [PROJECT_A, PROJECT_B, None])
def test_a_project_skill_is_offered_only_inside_its_project(client, test_state, setup_agent, open_project):
    """Bug: a skill tied to one show leaks into another show's chats, or into chats outside any project."""
    provider, _ = setup_agent
    create(client, project=PROJECT_A, body="SECRET-BODY-TEXT")
    body = turn(client, provider, call("use_skill", {"skill_id": "noir-looks"}), project_id=open_project)
    listed = "- noir-looks:" in provider.instructions[0]
    loaded = "SECRET-BODY-TEXT" in json.dumps(tool_return(test_state, body["request_id"], "use_skill")) if open_project == PROJECT_A else (
        "SECRET-BODY-TEXT" in saved_history(test_state, body["request_id"]))
    assert (listed, loaded) == ((True, True) if open_project == PROJECT_A else (False, False))


# 10
def test_use_skill_returns_the_full_instructions(client, test_state, setup_agent):
    """Bug: use_skill returns only the description, or cuts the text short."""
    provider, _ = setup_agent
    text = "# Steps\n\n" + "\n".join(f"{n}. Step number {n}." for n in range(1, 200))
    create(client, body=text)
    body = turn(client, provider, call("use_skill", {"skill_id": "noir-looks"}))
    result = tool_return(test_state, body["request_id"], "use_skill")
    assert result["instructions"] == text
    assert result["skill_id"] == "noir-looks"


# 11
def test_use_skill_with_an_unknown_id_is_a_retry_that_names_the_real_ids(client, test_state, setup_agent):
    """Bug: a misspelt skill id crashes the run instead of letting the model pick a real one."""
    provider, _ = setup_agent
    create(client)
    body = turn(client, provider, call("use_skill", {"skill_id": "noir-look"}), call("use_skill", {"skill_id": "noir-looks"}))
    assert "noir-looks" in retries(test_state, body["request_id"])
    assert tool_return(test_state, body["request_id"], "use_skill")["skill_id"] == "noir-looks"


# 12
def test_a_skill_file_edited_outside_the_app_is_used_by_the_next_message(client, test_state, setup_agent):
    """Bug: skills are cached, so an edit in a text editor needs a restart."""
    provider, _ = setup_agent
    create(client)
    turn(client, provider)
    path = skills_folder(test_state) / "noir-looks.md"
    path.write_text(path.read_text(encoding="utf-8").replace("Lighting and sound for noir shots.", "Neon-soaked night streets.")
                    .replace("name: Noir looks", "name: Neon looks"), encoding="utf-8")
    turn(client, provider)
    assert "Neon" in provider.instructions[-1]
    assert "Lighting and sound for noir shots." not in provider.instructions[-1]


# 13
def test_deleting_a_skill_removes_its_file_and_its_entry(client, test_state):
    """Bug: the skill vanishes from the panel but its file stays and comes back on reload, or the reverse."""
    saved = create(client)
    path = skills_folder(test_state) / f"{saved['id']}.md"
    assert path.is_file()
    assert client.delete(f"{SKILLS}/{saved['id']}").status_code == 200
    assert not path.exists()
    assert saved["id"] not in [skill["id"] for skill in client.get(SKILLS).json()["skills"]]
    assert client.delete(f"{SKILLS}/{saved['id']}").status_code == 404


# 14
def test_every_built_in_skill_parses_and_fits_the_limits():
    """Bug: a built-in skill with broken frontmatter or over the size limit ships with the app."""
    files = sorted(BUILTIN_DIR.glob("*.md"))
    assert len(files) >= 8
    for path in files:
        skill = parse(path.stem, path.read_text(encoding="utf-8"), builtin=True)
        assert not skill.error, (path.name, skill.error)
        check(skill.name, skill.description, skill.body)
        assert skill.enabled and not skill.project, path.name
