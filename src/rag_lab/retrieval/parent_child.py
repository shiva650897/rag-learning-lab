"""Tiny in-memory illustration of child -> parent expansion."""
from dataclasses import dataclass

@dataclass
class ChildChunk:
    child_id: str
    parent_id: str
    text: str

@dataclass
class ParentSection:
    parent_id: str
    title: str
    text: str

def expand_to_parents(
    matched_children: list[ChildChunk],
    parents: dict[str, ParentSection],
) -> list[ParentSection]:
    """Fetch each matching parent once, preserving the hit order."""
    seen, output = set(), []
    for child in matched_children:
        if child.parent_id not in seen and child.parent_id in parents:
            output.append(parents[child.parent_id])
            seen.add(child.parent_id)
    return output
