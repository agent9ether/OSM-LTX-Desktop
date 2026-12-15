"""Building ComfyUI API workflows (the JSON /prompt takes) node by node."""

from __future__ import annotations

Graph = dict[str, dict[str, object]]


class GraphBuilder:
    """Adds nodes with ids 1, 2, 3... Each add returns a link to the node's first output."""

    def __init__(self) -> None:
        self.graph: Graph = {}

    def add(self, class_type: str, **inputs: object) -> list[object]:
        node_id = str(len(self.graph) + 1)
        self.graph[node_id] = {"class_type": class_type, "inputs": inputs}
        return [node_id, 0]


def output(link: list[object], index: int) -> list[object]:
    """A link to another output of the same node."""
    return [link[0], index]
