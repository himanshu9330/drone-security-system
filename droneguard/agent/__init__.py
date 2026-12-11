"""Grounded Q&A agent package for DroneGuard."""

from __future__ import annotations

import requests  # re-exported for test mocking

from droneguard.agent.agent import Answer, ask
from droneguard.agent.answer import compose_answer
from droneguard.agent.legacy import (
    AgentState,
    _facts_only_guard,
    answer_from_rows_with_llm,
    answer_in_thread,
    answer_question,
    build_agent_graph,
    run_agent,
)
from droneguard.agent.router import Route, classify_route

__all__ = [
    "Answer",
    "Route",
    "ask",
    "classify_route",
    "compose_answer",
    "AgentState",
    "_facts_only_guard",
    "answer_from_rows_with_llm",
    "answer_in_thread",
    "answer_question",
    "build_agent_graph",
    "run_agent",
    "requests",
]
