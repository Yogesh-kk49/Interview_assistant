# Copyright (c) 2026 YK Product. All rights reserved.
"""Question segmentation and fragment aggregation for LocalCoach.

Merges speech-to-text fragments arriving within a 2.5-second time window
into a single coherent question utterance.
"""

import logging

logger = logging.getLogger(__name__)


class QuestionSegmenter:
    """Aggregates streaming transcription fragments into unified question utterances."""

    def __init__(self, timeout_threshold: float = 2.5) -> None:
        """Initialize QuestionSegmenter.

        Args:
            timeout_threshold: Inactivity duration in seconds that demarcates
                              the end of a question segment (default 2.5s).
        """
        self.timeout_threshold: float = timeout_threshold
        self._fragments: list[str] = []
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        """Reset internal fragment buffer and timestamp tracking."""
        self._fragments.clear()
        self._last_timestamp = None

    def feed(self, text: str, timestamp: float) -> str | None:
        """Feed a new transcribed text fragment with its arrival timestamp.

        If the incoming fragment arrives more than `timeout_threshold` (2.5s)
        after the previous fragment, the accumulated buffer is treated as complete
        and returned, while the new fragment begins the subsequent segment.
        If the fragment arrives within 2.5s, it is merged into the current segment.

        Args:
            text: Transcribed text fragment.
            timestamp: Monotonic or epoch timestamp in seconds.

        Returns:
            Merged complete question string if a boundary occurred, or None if still accumulating.
        """
        clean_text = text.strip() if text else ""

        # If empty text is fed, check if timeout threshold has elapsed
        if not clean_text:
            return self.check_timeout(timestamp)

        if self._last_timestamp is not None:
            gap = timestamp - self._last_timestamp

            if gap >= self.timeout_threshold and self._fragments:
                # Time gap exceeded: complete the previous question utterance
                completed_question = self._merge_fragments()
                # Start new accumulation buffer with current fragment
                self._fragments = [clean_text]
                self._last_timestamp = timestamp
                return completed_question

            # Still within 2.5s window: accumulate fragment
            self._fragments.append(clean_text)
            self._last_timestamp = timestamp
            return None

        # First fragment in accumulation sequence
        self._fragments = [clean_text]
        self._last_timestamp = timestamp
        return None

    def check_timeout(self, current_timestamp: float) -> str | None:
        """Check if silence since the last fragment exceeds the timeout threshold.

        Args:
            current_timestamp: Current time in seconds.

        Returns:
            Merged question text if timed out, or None if still within threshold or empty.
        """
        if self._last_timestamp is None or not self._fragments:
            return None

        elapsed = current_timestamp - self._last_timestamp
        if elapsed >= self.timeout_threshold:
            return self.flush()

        return None

    def flush(self) -> str | None:
        """Force flush and return any currently buffered question fragments.

        Returns:
            Merged question string, or None if buffer was empty.
        """
        if not self._fragments:
            self._last_timestamp = None
            return None

        merged = self._merge_fragments()
        self.reset()
        return merged if merged else None

    def _merge_fragments(self) -> str:
        """Helper to cleanly merge accumulated fragments with appropriate spacing."""
        parts: list[str] = []
        for frag in self._fragments:
            item = frag.strip()
            if item:
                parts.append(item)

        if not parts:
            return ""

        merged = " ".join(parts)
        # Normalize double spaces or spacing before punctuation
        merged = " ".join(merged.split())
        return merged
