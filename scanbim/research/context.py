"""Causal nesting of actions (event_id / parent_event_id) across nested tool calls."""
from __future__ import annotations

import contextlib
import contextvars
import uuid

_stack = contextvars.ContextVar("scanbim_research_frames", default=())


class Frame:
    __slots__ = ("event_id", "parent_event_id", "tool", "actor", "depth", "emitted", "geometry_changed",
                 "llm_request_id")

    def __init__(self, tool, actor, parent):
        self.event_id = uuid.uuid4().hex
        self.parent_event_id = parent.event_id if parent else None
        self.tool, self.actor = tool, actor
        self.depth = parent.depth + 1 if parent else 0
        self.emitted = False
        self.geometry_changed = False
        self.llm_request_id = parent.llm_request_id if parent else None


def current():
    frames = _stack.get()
    return frames[-1] if frames else None


@contextlib.contextmanager
def action(tool, actor="agent", llm_request_id=None):
    parent = current()
    frame = Frame(tool, actor, parent)
    if llm_request_id:
        frame.llm_request_id = llm_request_id
    token = _stack.set(_stack.get() + (frame,))
    try:
        yield frame
    finally:
        _stack.reset(token)
