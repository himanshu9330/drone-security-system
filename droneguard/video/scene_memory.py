"""Sliding window of structured earlier-frame notes for VLM continuity."""

from __future__ import annotations

from typing import Optional

from droneguard.video.vlm import FrameState


class SceneMemory:
    """Keeps the last max_items structured frame summaries built by Python."""

    def __init__(self, max_items: int = 3) -> None:
        self.max_items = max_items
        self._items: list[str] = []

    def add(self, t_seconds: float, frame_state: Optional[FrameState]) -> None:
        if frame_state is None:
            line = f"t={t_seconds:.0f}s: frame unavailable"
        elif not frame_state.objects:
            line = f"t={t_seconds:.0f}s: nothing visible"
        else:
            parts = [
                f"{obj.label} ({obj.description or 'no description'}) {obj.activity} in {obj.zone}"
                for obj in frame_state.objects
            ]
            line = f"t={t_seconds:.0f}s: " + "; ".join(parts)

        self._items.append(line)
        if len(self._items) > self.max_items:
            self._items = self._items[-self.max_items :]

    def lines(self) -> list[str]:
        return list(self._items)
