# LexAgent v2.0 | Phase 2 | src/agents/__init__.py
"""Agent nodes for the DVA+ debate pipeline."""

from src.agents.prosecutor_agent import prosecutor_node
from src.agents.defense_agent import defense_node
from src.agents.reflection_agent import reflection_node
from src.agents.judge_agent import judge_node

__all__ = [
    "prosecutor_node",
    "defense_node",
    "reflection_node",
    "judge_node",
]
