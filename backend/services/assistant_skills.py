"""OSM: the assistant's skills. A skill is a Markdown file of instructions with a name and a description.

Skills live as files in ``<app data>/assistant-skills/<id>.md`` so they can also be edited in any text
editor. Each file starts with YAML frontmatter::

    ---
    name: LTX shot prompts
    description: Writing LTX video prompts for one shot.
    enabled: true
    project:            # a project id: only offered inside that project. Empty: every project.
    ---
    The instructions.

The assistant sees only the ids and descriptions of the skills that apply, and loads a skill's text
with the use_skill tool when a task needs it, so a long skill costs nothing until it is used.

Built-in skills ship in ``shared/assistant-skills``. They are copied into the folder once, the first
time it is opened; after that they are the user's to edit or delete. Restore copies back the built-ins
that are missing and leaves edited ones alone.
"""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import cast

import yaml

MAX_NAME = 80
MAX_DESCRIPTION = 400
MAX_BODY = 24_000
# The instructions list at most this many skills; more is noise for a local model.
MAX_LISTED = 40
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_SEEDED_MARKER = ".builtins-seeded"
BUILTIN_DIR = Path(__file__).resolve().parents[2] / "shared" / "assistant-skills"


class SkillError(ValueError):
    """A skill that cannot be saved as given; the message is for the user."""


@dataclass(frozen=True)
class Skill:
    id: str
    name: str
    description: str
    body: str
    enabled: bool = True
    project: str = ""
    builtin: bool = False
    # Set when the file could not be read; the skill is then never offered to the assistant.
    error: str = ""

    def applies_to(self, project_id: str | None) -> bool:
        return self.enabled and not self.error and (not self.project or self.project == project_id)


def valid_id(skill_id: str) -> bool:
    return bool(_ID.match(skill_id))


def slug(name: str) -> str:
    """A file id from a skill name: lowercase letters, digits and dashes."""
    text = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:64].strip("-")
    return text or "skill"


def parse(skill_id: str, text: str, *, builtin: bool = False) -> Skill:
    """A skill from a file's text. Broken frontmatter gives a skill with ``error`` set, not an exception."""
    match = re.match(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", text, re.DOTALL)
    if match is None:
        return Skill(id=skill_id, name=skill_id, description="", body=text, builtin=builtin,
                     error="The file has no frontmatter (a --- block with name and description).")
    try:
        meta: object = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError as exc:
        return Skill(id=skill_id, name=skill_id, description="", body=match.group(2), builtin=builtin,
                     error=f"The frontmatter is not valid YAML: {exc}".splitlines()[0])
    if not isinstance(meta, dict):
        return Skill(id=skill_id, name=skill_id, description="", body=match.group(2), builtin=builtin,
                     error="The frontmatter must be key: value lines.")
    meta = cast(dict[str, object], meta)
    name = str(meta.get("name") or skill_id).strip()
    description = str(meta.get("description") or "").strip()
    enabled = meta.get("enabled", True)
    project = meta.get("project") or ""
    error = "" if description else "The skill has no description, so the assistant cannot tell when to use it."
    return Skill(id=skill_id, name=name, description=description, body=match.group(2).strip(),
                 enabled=enabled is not False, project=str(project).strip(), builtin=builtin, error=error)


def render(skill: Skill) -> str:
    meta = {"name": skill.name, "description": skill.description, "enabled": skill.enabled, "project": skill.project}
    head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=10_000).strip()
    return f"---\n{head}\n---\n\n{skill.body.strip()}\n"


def check(name: str, description: str, body: str) -> None:
    """Raises ``SkillError`` for a skill that is empty or over the size limits."""
    if not name.strip():
        raise SkillError("Give the skill a name.")
    if len(name) > MAX_NAME:
        raise SkillError(f"The name is over {MAX_NAME} characters.")
    if not description.strip():
        raise SkillError("Give the skill a description: the assistant reads it to decide when to use the skill.")
    if len(description) > MAX_DESCRIPTION:
        raise SkillError(f"The description is over {MAX_DESCRIPTION} characters.")
    if not body.strip():
        raise SkillError("The skill has no instructions.")
    if len(body) > MAX_BODY:
        raise SkillError(f"The instructions are over {MAX_BODY:,} characters. Split them into two skills.")


class SkillStore:
    """The skills folder. Reads the files on every call, so edits made outside the app show at once."""

    def __init__(self, root: Path, builtin_dir: Path = BUILTIN_DIR) -> None:
        self._root, self._builtin_dir = root, builtin_dir
        self._lock = RLock()
        self._ready = False

    def _builtin_ids(self) -> set[str]:
        if not self._builtin_dir.is_dir():
            return set()
        return {path.stem for path in self._builtin_dir.glob("*.md") if valid_id(path.stem)}

    def _folder(self) -> Path:
        """The folder, created and seeded with the built-ins the first time."""
        with self._lock:
            if not self._ready:
                self._root.mkdir(parents=True, exist_ok=True)
                marker = self._root / _SEEDED_MARKER
                if not marker.exists():
                    self._copy_missing_builtins()
                    marker.write_text("The built-in skills were copied here once. Delete this file to copy them again.\n", encoding="utf-8")
                self._ready = True
        return self._root

    def _copy_missing_builtins(self) -> list[str]:
        copied: list[str] = []
        for skill_id in sorted(self._builtin_ids()):
            target = self._root / f"{skill_id}.md"
            if not target.exists():
                shutil.copyfile(self._builtin_dir / f"{skill_id}.md", target)
                copied.append(skill_id)
        return copied

    def _path(self, skill_id: str) -> Path:
        if not valid_id(skill_id):
            raise SkillError("A skill id is lowercase letters, digits and dashes.")
        return self._folder() / f"{skill_id}.md"

    def all(self) -> list[Skill]:
        builtins = self._builtin_ids()
        skills: list[Skill] = []
        for path in sorted(self._folder().glob("*.md")):
            if not valid_id(path.stem):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                skills.append(Skill(id=path.stem, name=path.stem, description="", body="", error=f"Cannot read the file: {exc}"))
                continue
            skills.append(parse(path.stem, text, builtin=path.stem in builtins))
        return skills

    def get(self, skill_id: str) -> Skill | None:
        path = self._path(skill_id)
        if not path.is_file():
            return None
        return parse(skill_id, path.read_text(encoding="utf-8"), builtin=skill_id in self._builtin_ids())

    def offered(self, project_id: str | None) -> list[Skill]:
        """The skills the assistant may use in this project (or outside any project, with None)."""
        return [skill for skill in self.all() if skill.applies_to(project_id)][:MAX_LISTED]

    def save(self, skill_id: str | None, *, name: str, description: str, body: str, enabled: bool = True, project: str = "") -> Skill:
        """Writes a skill; a new one (no id) gets an id from its name. Returns the saved skill."""
        check(name, description, body)
        with self._lock:
            if skill_id is None:
                base = slug(name)
                skill_id, n = base, 2
                while self._path(skill_id).exists():
                    skill_id, n = f"{base[:60]}-{n}", n + 1
            path = self._path(skill_id)
            skill = Skill(id=skill_id, name=name.strip(), description=" ".join(description.split()), body=body.strip(),
                          enabled=enabled, project=project.strip())
            path.write_text(render(skill), encoding="utf-8")
        return self.get(skill_id) or skill

    def delete(self, skill_id: str) -> bool:
        path = self._path(skill_id)
        with self._lock:
            if not path.is_file():
                return False
            path.unlink()
        return True

    def restore_builtins(self) -> list[str]:
        """Copies back the built-in skills that are missing; returns their ids. Edited ones stay as they are."""
        with self._lock:
            self._folder()
            return self._copy_missing_builtins()

    @property
    def folder(self) -> Path:
        return self._folder()
