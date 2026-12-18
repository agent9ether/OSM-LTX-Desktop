"""OSM: use_skill, which loads one of the user's skills. The instructions list the skills that apply.

A long skill comes back as its opening text and a list of its sections; the model then loads the
section it needs, so one skill costs about a kilobyte of context instead of several.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field, JsonValue
from pydantic_ai import ModelRetry, RunContext

from handlers.assistant_tools import AssistantDeps, tools
from services.assistant_run import AssistantRun
from services.assistant_skills import SkillError
from services.markdown_sections import find_section, outline, sections

# Texts up to this size come back whole. The built-in model has a 16K context, so its limit is lower.
WHOLE_LIMIT = 8000
LOCAL_WHOLE_LIMIT = 2500


def whole_limit(run: AssistantRun) -> int:
    return LOCAL_WHOLE_LIMIT if run.provider == "local" else WHOLE_LIMIT


def part_of(text: str, section: str | None, limit: int, *, what: str) -> dict[str, JsonValue]:
    """`text` whole when it is short or has no sections; else its opening and outline, or one section.
    Raises ModelRetry for a section that is not there, with the outline."""
    intro, found = sections(text)
    if section:
        if not found:
            return {"text": text, "note": f"This {what} has no sections; this is all of it."}
        match = find_section(found, section)
        if match is None:
            raise ModelRetry(f"This {what} has no section {section!r}. Its sections: {'; '.join(outline(found))}.")
        return {"section": match.title, "text": match.text}
    if len(text) <= limit or not found:
        return {"text": text}
    return {"text": intro, "sections": list(outline(found)),
            "note": f"This is the start of a long {what}. Call again with section set to the part you need "
                    "(a title from sections, or its number)."}


@tools.tool
async def use_skill(ctx: RunContext[AssistantDeps], skill_id: Annotated[
        str, Field(description="A skill id from the Skills list in your instructions.")],
        section: Annotated[str | None, Field(
            description="Load only this section: a title (or number) from the sections a first call listed.")] = None,
) -> dict[str, JsonValue]:
    """Load a skill's instructions. Call it before a task that matches a listed skill, then follow them.
    A long skill returns its start and a list of sections; load the sections the task needs."""
    store = ctx.deps.skills
    if store is None:
        return {"error": "Skills are not available here."}
    workspace = ctx.deps.run.request.workspace
    project_id = workspace.project_id if workspace else None
    offered = store.offered(project_id)
    by_id = {skill.id: skill for skill in offered}
    skill = by_id.get(skill_id.strip())
    if skill is None:
        try:
            other = store.get(skill_id.strip())
        except SkillError:
            other = None
        known = ", ".join(by_id) or "none"
        if other is not None and not other.enabled:
            raise ModelRetry(f"The skill {skill_id} is turned off. Skills you can use: {known}.")
        if other is not None and other.project:
            raise ModelRetry(f"The skill {skill_id} belongs to another project. Skills you can use: {known}.")
        raise ModelRetry(f"There is no skill {skill_id!r}. Skills you can use: {known}.")
    loaded = part_of(skill.body, section, whole_limit(ctx.deps.run), what="skill")
    text = loaded.pop("text")
    return {"skill_id": skill.id, "name": skill.name, "instructions": text, **loaded}
