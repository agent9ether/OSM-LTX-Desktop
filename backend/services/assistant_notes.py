"""OSM: the assistant's notes: a folder of Markdown files, such as an Obsidian vault.

The assistant keeps story bibles, characters and continuity here and reads only what a task needs:
search_notes finds notes by keyword (no embedding model, no GPU), read_note loads one note or one
section of it, write_note adds to a note. Paths are relative to the folder, with forward slashes, as
Obsidian shows them. Folders that start with a dot (.obsidian, .trash, .osm-backups) are skipped.

Before a note is changed its old text is copied to ``.osm-backups``, keeping the last BACKUPS_PER_NOTE
copies of each note. Notes are never deleted from here.
"""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from services.markdown_sections import find_section, sections

MAX_FILES = 5000
MAX_NOTE_BYTES = 1_000_000
MAX_WRITE = 50_000
BACKUPS_PER_NOTE = 10
BACKUP_DIR = ".osm-backups"
_LINK = re.compile(r"\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]")
_WORD = re.compile(r"[\w'-]{2,}", re.UNICODE)
WriteMode = Literal["append", "replace", "replace_section"]


class NoteError(ValueError):
    """A note path or change that is refused; the message is for the model or the user."""


@dataclass(frozen=True)
class Hit:
    path: str
    title: str
    section: str
    snippet: str
    score: int


def _title(path: str) -> str:
    return PurePosixPath(path).stem


class NoteStore:
    def __init__(self, root: Path, *, writable: bool = True) -> None:
        self.root, self.writable = root, writable

    # Paths ----------------------------------------------------------------

    def _rel(self, path: str) -> str:
        """A clean relative note path ending in .md. Raises NoteError for one that leaves the folder."""
        text = path.strip().replace("\\", "/").strip("/")
        if not text:
            raise NoteError("Give a note path, e.g. Characters/Mara.md.")
        parts = PurePosixPath(text).parts
        if text.startswith("/") or re.match(r"^[A-Za-z]:", text) or any(part in ("..", ".") for part in parts):
            raise NoteError("A note path is relative to the notes folder, with no '..'.")
        if any(part.startswith(".") for part in parts):
            raise NoteError("Folders that start with a dot are not notes.")
        return text if text.lower().endswith(".md") else f"{text}.md"

    def _file(self, rel: str) -> Path:
        root = self.root.resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root):
            raise NoteError("That note is outside the notes folder.")
        return target

    def _files(self) -> list[tuple[str, Path]]:
        """Every note, as (relative path, file), skipping dot folders; at most MAX_FILES."""
        if not self.root.is_dir():
            return []
        found: list[tuple[str, Path]] = []
        root = self.root.resolve()
        for path in root.rglob("*.md"):
            rel = path.relative_to(root).as_posix()
            if any(part.startswith(".") for part in PurePosixPath(rel).parts) or not path.is_file():
                continue
            found.append((rel, path))
            if len(found) >= MAX_FILES:
                break
        return sorted(found)

    def resolve(self, name: str) -> str:
        """A note path from a path or, as in Obsidian, a bare note name. Raises NoteError if none or several."""
        rel = self._rel(name)
        if self._file(rel).is_file():
            return rel
        wanted = _title(rel).lower()
        matches = [path for path, _ in self._files() if _title(path).lower() == wanted]
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise NoteError(f"Several notes are named {_title(rel)!r}: {', '.join(matches[:10])}. Give the path.")
        raise NoteError(f"There is no note {name!r}. Use search_notes or list_notes to find it.")

    def _read(self, path: Path) -> str:
        if path.stat().st_size > MAX_NOTE_BYTES:
            raise NoteError("That note is over 1 MB; it is not read here.")
        return path.read_text(encoding="utf-8", errors="replace")

    # Reading --------------------------------------------------------------

    def count(self) -> int:
        return len(self._files())

    def list(self, folder: str = "", limit: int = 100) -> dict[str, object]:
        """Notes in `folder` (and below), newest first, and the folders directly inside it."""
        prefix = ""
        if folder.strip().strip("/"):
            prefix = self._rel(folder).removesuffix(".md").rstrip("/") + "/"
        notes = [(rel, path) for rel, path in self._files() if rel.startswith(prefix)]
        notes.sort(key=lambda item: item[1].stat().st_mtime, reverse=True)
        folders = sorted({rel[len(prefix):].split("/")[0] for rel, _ in notes if "/" in rel[len(prefix):]})
        return {"folder": prefix.rstrip("/"), "total": len(notes), "folders": folders,
                "notes": [{"path": rel, "title": _title(rel)} for rel, _ in notes[:limit]]}

    def search(self, query: str, limit: int = 8) -> list[Hit]:
        """Notes ranked by how many of the query's words they hold, then by how often; a word in the
        note's name counts more. Each hit has the section and a snippet around the first match."""
        terms = list(dict.fromkeys(word.lower() for word in _WORD.findall(query)))
        if not terms:
            raise NoteError("Search with one or more words.")
        hits: list[tuple[int, int, Hit]] = []
        for rel, path in self._files():
            try:
                text = self._read(path)
            except (OSError, NoteError):
                continue
            lower, name = text.lower(), rel.lower()
            counts = {term: lower.count(term) + 5 * name.count(term) for term in terms}
            matched = sum(1 for value in counts.values() if value)
            if not matched:
                continue
            # The snippet shows the rarest word found, preferring words not in the note's name: the name
            # already explains those, and the rare word says most about why this note matched.
            present = [term for term in terms if term in lower]
            first = lower.find(min(present, key=lambda term: (term in name, lower.count(term)))) if present else -1
            hits.append((matched, sum(counts.values()), Hit(
                path=rel, title=_title(rel), section=_section_at(text, first) if first >= 0 else "",
                snippet=_snippet(text, first) if first >= 0 else text[:200].strip(), score=sum(counts.values()))))
        hits.sort(key=lambda item: (-item[0], -item[1], item[2].path))
        return [hit for _, _, hit in hits[:limit]]

    def read(self, name: str) -> tuple[str, str]:
        rel = self.resolve(name)
        return rel, self._read(self._file(rel))

    # Writing --------------------------------------------------------------

    def write(self, name: str, content: str, mode: WriteMode = "append", section: str | None = None) -> dict[str, object]:
        """Adds to, replaces, or replaces one section of a note; creates it if missing. Returns what changed."""
        if not self.writable:
            raise NoteError("The user has not let the assistant change notes. Show the text in your reply instead.")
        if len(content) > MAX_WRITE:
            raise NoteError(f"That is over {MAX_WRITE:,} characters; write it in parts.")
        if not content.strip():
            raise NoteError("There is nothing to write.")
        try:
            rel = self.resolve(name)
        except NoteError:
            rel = self._rel(name)
        target = self._file(rel)
        old = self._read(target) if target.is_file() else None
        if mode == "replace_section":
            if not section:
                raise NoteError("replace_section needs the section title.")
            new = _replace_section(old or "", section, content)
        elif mode == "replace" or old is None:
            new = content.rstrip() + "\n"
        else:
            new = old.rstrip() + "\n\n" + content.strip() + "\n"
        if old is not None:
            self._backup(rel, target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(new, encoding="utf-8")
        return {"path": rel, "created": old is None, "mode": mode, "characters": len(new)}

    def _backup(self, rel: str, target: Path) -> None:
        folder = self.root.resolve() / BACKUP_DIR / PurePosixPath(rel).parent
        folder.mkdir(parents=True, exist_ok=True)
        stem = PurePosixPath(rel).stem
        now = time.time_ns()
        # Names sort in time order (seconds, then nanoseconds), so the oldest are the ones removed.
        shutil.copyfile(target, folder / f"{stem}.{time.strftime('%Y%m%d-%H%M%S', time.localtime(now // 1_000_000_000))}-{now % 1_000_000_000:09d}.md")
        kept = sorted(folder.glob(f"{glob_escape(stem)}.*.md"))
        for extra in kept[:-BACKUPS_PER_NOTE]:
            extra.unlink(missing_ok=True)


def glob_escape(text: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", text)


def links(text: str) -> list[str]:
    """The notes a note links to with [[wikilinks]], in order, at most 30."""
    return list(dict.fromkeys(match.strip() for match in _LINK.findall(text)))[:30]


def _snippet(text: str, at: int, width: int = 240) -> str:
    start = max(0, at - width // 3)
    piece = " ".join(text[start:start + width].split())
    return ("…" if start else "") + piece + ("…" if start + width < len(text) else "")


def _section_at(text: str, at: int) -> str:
    """The title of the last heading before character `at`, or ''."""
    title = ""
    for match in re.finditer(r"^#{1,6}[ \t]+(.+?)[ \t#]*$", text[:at], re.M):
        title = match.group(1).strip()
    return title


def _replace_section(text: str, section: str, content: str) -> str:
    """`text` with the section named `section` replaced by `content` (which should start with its own
    heading); a section that is not there is added at the end."""
    _, found = sections(text)
    match = find_section(found, section)
    body = content.strip()
    if match is None:
        if not body.startswith("#"):
            body = f"## {section.strip()}\n\n{body}"
        return (text.rstrip() + "\n\n" if text.strip() else "") + body + "\n"
    if not body.startswith("#"):
        body = text[text.index(match.text):].splitlines()[0] + "\n\n" + body
    return text.replace(match.text, body, 1).rstrip() + "\n"

