"""OSM: splitting Markdown into heading sections, so the assistant can load one part of a long text.

Used by use_skill and read_note: a long skill or note comes back as its opening text plus a list of
its sections, and the model asks for the section it needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_FENCE = re.compile(r"^\s*(```|~~~)")


@dataclass(frozen=True)
class Section:
    title: str
    level: int
    # The heading line and everything up to the next heading of the same or a higher level.
    text: str


def sections(text: str) -> tuple[str, list[Section]]:
    """The text before the first heading below the top title, and each section after it.

    A single top "# Title" line stays in the opening text, so a document whose only heading is its
    title has no sections. Headings inside code fences are not headings.
    """
    lines = text.splitlines()
    starts: list[tuple[int, int, str]] = []
    in_fence = False
    for index, line in enumerate(lines):
        if _FENCE.match(line):
            in_fence = not in_fence
            continue
        match = None if in_fence else _HEADING.match(line)
        if match:
            starts.append((index, len(match.group(1)), match.group(2).strip()))
    level_one = [start for start in starts if start[1] == 1]
    if len(level_one) == 1 and starts and starts[0] == level_one[0]:
        starts = starts[1:]
    if not starts:
        return text.strip(), []
    found: list[Section] = []
    for position, (index, level, title) in enumerate(starts):
        end = next((other for other, other_level, _ in starts[position + 1:] if other_level <= level), len(lines))
        found.append(Section(title=title, level=level, text="\n".join(lines[index:end]).strip()))
    return "\n".join(lines[:starts[0][0]]).strip(), found


def outline(found: list[Section]) -> list[str]:
    """Section titles, indented by level, for the model to pick from."""
    top = min((section.level for section in found), default=1)
    return [f"{'  ' * (section.level - top)}{section.title}" for section in found]


def _key(title: str) -> str:
    """A title for matching: lowercase words, without a leading "2." or "3)" section number."""
    return re.sub(r"[^a-z0-9]+", " ", re.sub(r"^\s*\d+[.)]\s*", "", title.lower())).strip()


def find_section(found: list[Section], wanted: str) -> Section | None:
    """The section named `wanted`: a 1-based section number, the exact title (case, punctuation and a
    leading number ignored), then the one title that contains it."""
    if wanted.strip().isdigit():
        number = int(wanted.strip())
        return found[number - 1] if 1 <= number <= len(found) else None
    key = _key(wanted)
    if not key:
        return None
    exact = [section for section in found if _key(section.title) == key]
    if exact:
        return exact[0]
    partial = [section for section in found if key in _key(section.title)]
    return partial[0] if len(partial) == 1 else None
