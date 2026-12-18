"""OSM: the assistant's notes tools: search, list, read and write notes in the user's notes folder.

The folder is set in the assistant's Skills panel (an Obsidian vault works). Reading costs only what
is loaded: search returns snippets, and a long note comes back as its start and a list of sections.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, JsonValue
from pydantic_ai import ModelRetry, RunContext

from handlers.assistant_skill_tools import part_of, whole_limit
from handlers.assistant_tools import AssistantDeps, tools
from services.assistant_notes import NoteError, NoteStore, WriteMode, links

NotePath = Annotated[str, Field(description='A note path from search_notes or list_notes, e.g. "Characters/Mara.md", or just a note name.')]


def _store(deps: AssistantDeps) -> NoteStore:
    if deps.notes is None:
        raise ModelRetry("Notes are not available here. Do not call notes tools in this chat.")
    return deps.notes


@tools.tool
async def search_notes(ctx: RunContext[AssistantDeps], query: Annotated[
        str, Field(description="Words to find, e.g. a character, place or event: \"Mara jacket\".")],
        limit: Annotated[int, Field(ge=1, le=20)] = 8) -> dict[str, JsonValue]:
    """Search the user's notes (story bible, characters, continuity) by keyword. Returns the best notes
    with the section and a snippet where the words appear; read_note loads more."""
    try:
        hits = _store(ctx.deps).search(query, limit)
    except NoteError as exc:
        raise ModelRetry(str(exc)) from exc
    return {"results": [{"path": hit.path, "section": hit.section, "snippet": hit.snippet} for hit in hits],
            **({} if hits else {"note": "No note has these words. Try other words, or list_notes."})}


@tools.tool
async def list_notes(ctx: RunContext[AssistantDeps], folder: Annotated[
        str, Field(description='A folder in the notes, e.g. "Characters". Empty: all notes.')] = "") -> dict[str, JsonValue]:
    """List the user's notes, newest first, and the folders in them."""
    try:
        listed = _store(ctx.deps).list(folder)
    except NoteError as exc:
        raise ModelRetry(str(exc)) from exc
    return listed  # type: ignore[return-value]


@tools.tool
async def read_note(ctx: RunContext[AssistantDeps], path: NotePath, section: Annotated[
        str | None, Field(description="Load only this section: a title (or number) from the sections a first read listed.")] = None,
) -> dict[str, JsonValue]:
    """Read one of the user's notes. A long note returns its start and a list of sections; load the
    section you need. Links lists the notes it links to ([[wikilinks]])."""
    store = _store(ctx.deps)
    try:
        rel, text = store.read(path)
    except NoteError as exc:
        raise ModelRetry(str(exc)) from exc
    loaded = part_of(text, section, whole_limit(ctx.deps.run), what="note")
    found = links(text)
    return {"path": rel, **loaded, **({"links": list(found)} if found else {})}


@tools.tool
async def write_note(ctx: RunContext[AssistantDeps], path: NotePath, content: Annotated[
        str, Field(description="Markdown to write.")],
        mode: Annotated[WriteMode, Field(
            description="append: add to the end (default); replace: the whole note; replace_section: one section.")] = "append",
        section: Annotated[str | None, Field(description="For replace_section: the section's title.")] = None,
) -> dict[str, JsonValue]:
    """Add to or change one of the user's notes, or create one. Use it to record what should be remembered
    (a new character's look, what happened in an episode). The old text is kept in a backup. Tell the user
    what you wrote."""
    try:
        written = _store(ctx.deps).write(path, content, mode, section)
    except NoteError as exc:
        raise ModelRetry(str(exc)) from exc
    except OSError as exc:
        return {"error": f"The note could not be written: {exc}"}
    return written  # type: ignore[return-value]
