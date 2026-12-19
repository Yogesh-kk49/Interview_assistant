# Copyright (c) 2026 YK Product. All rights reserved.
"""Streaming filter to strip <think>...</think> blocks from LLM outputs.

Designed for models like Qwen 2.5/3.5, DeepSeek R1, and other reasoning models
that emit reasoning thoughts within `<think>` tags.
"""

from enum import Enum, auto


class ThinkFilterState(Enum):
    """Internal states for the ThinkFilter state machine."""

    NORMAL = auto()
    IN_TAG = auto()
    IN_THINK = auto()
    IN_CLOSE_TAG = auto()


class ThinkFilter:
    """Streaming filter that strips <think>...</think> blocks on the fly.

    Handles split tags across chunk boundaries, partial non-tag '<' sequences,
    multiple think blocks, and nested think tags.
    """

    OPEN_TAG: str = "<think>"
    CLOSE_TAG: str = "</think>"

    def __init__(self) -> None:
        """Initialize the ThinkFilter with default NORMAL state."""
        self._state: ThinkFilterState = ThinkFilterState.NORMAL
        self._buffer: list[str] = []
        self._think_depth: int = 0

    def reset(self) -> None:
        """Reset the filter state and clear all buffers."""
        self._state = ThinkFilterState.NORMAL
        self._buffer.clear()
        self._think_depth = 0

    def get_pending(self) -> str:
        """Return any buffered non-think text at the end of the stream.

        If the stream ended while buffering an incomplete opening tag that was
        never completed, that buffered text is returned as normal text.
        If the stream ended while inside thinking, empty string is returned.
        """
        if self._state in (ThinkFilterState.NORMAL, ThinkFilterState.IN_TAG):
            pending = "".join(self._buffer)
            self._buffer.clear()
            self._state = ThinkFilterState.NORMAL
            return pending

        # In IN_THINK or IN_CLOSE_TAG, content is within a thinking block
        self._buffer.clear()
        return ""

    def feed(self, chunk: str) -> str:
        """Feed a chunk of streaming text and return only non-think content.

        Args:
            chunk: Incoming text chunk from the LLM stream.

        Returns:
            Filtered text with think tags and thinking content removed.
        """
        if not chunk:
            return ""

        output: list[str] = []

        for char in chunk:
            if self._state == ThinkFilterState.NORMAL:
                if char == "<":
                    self._state = ThinkFilterState.IN_TAG
                    self._buffer = ["<"]
                else:
                    output.append(char)

            elif self._state == ThinkFilterState.IN_TAG:
                self._buffer.append(char)
                self._resolve_in_tag(output)

            elif self._state == ThinkFilterState.IN_THINK:
                if char == "<":
                    self._state = ThinkFilterState.IN_CLOSE_TAG
                    self._buffer = ["<"]
                else:
                    # Inside thinking block, consume silently
                    pass

            elif self._state == ThinkFilterState.IN_CLOSE_TAG:
                self._buffer.append(char)
                self._resolve_in_close_tag()

        return "".join(output)

    def _resolve_in_tag(self, output: list[str]) -> None:
        """Resolve buffered characters while in IN_TAG state."""
        while self._buffer:
            buf_str = "".join(self._buffer)
            buf_lower = buf_str.lower()

            if self.OPEN_TAG.startswith(buf_lower):
                if buf_lower == self.OPEN_TAG:
                    self._state = ThinkFilterState.IN_THINK
                    self._think_depth = 1
                    self._buffer.clear()
                # Else: matching valid prefix of <think>, keep buffering
                break
            else:
                # Buffer cannot match <think>. Find next '<' if any.
                next_lt = buf_str.find("<", 1)
                if next_lt != -1:
                    output.append(buf_str[:next_lt])
                    self._buffer = list(buf_str[next_lt:])
                    # Loop re-evaluates the rest
                else:
                    output.append(buf_str)
                    self._buffer.clear()
                    self._state = ThinkFilterState.NORMAL
                    break

    def _resolve_in_close_tag(self) -> None:
        """Resolve buffered characters while in IN_CLOSE_TAG state."""
        while self._buffer:
            buf_str = "".join(self._buffer)
            buf_lower = buf_str.lower()

            matches_close = self.CLOSE_TAG.startswith(buf_lower)
            matches_open = self.OPEN_TAG.startswith(buf_lower)

            if matches_close or matches_open:
                if buf_lower == self.CLOSE_TAG:
                    self._think_depth -= 1
                    self._buffer.clear()
                    if self._think_depth <= 0:
                        self._think_depth = 0
                        self._state = ThinkFilterState.NORMAL
                    else:
                        self._state = ThinkFilterState.IN_THINK
                elif buf_lower == self.OPEN_TAG:
                    # Nested <think> block
                    self._think_depth += 1
                    self._buffer.clear()
                    self._state = ThinkFilterState.IN_THINK
                # Else: matching valid prefix of </think> or <think>, keep buffering
                break
            else:
                # Buffer does not match close tag or open tag prefix.
                # Check if there is another '<' further along in the buffer.
                next_lt = buf_str.find("<", 1)
                if next_lt != -1:
                    self._buffer = list(buf_str[next_lt:])
                    # Loop re-evaluates
                else:
                    self._buffer.clear()
                    self._state = ThinkFilterState.IN_THINK
                    break
