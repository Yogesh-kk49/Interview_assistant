"""Tests for QuestionSegmenter."""
import pytest
from localcoach.detection.segmenter import QuestionSegmenter


class TestQuestionSegmenter:
    """Test fragment aggregation and 2.5s time window boundary handling."""

    def test_single_fragment_within_window(self):
        segmenter = QuestionSegmenter(timeout_threshold=2.5)
        res1 = segmenter.feed("What is", timestamp=10.0)
        assert res1 is None

        res2 = segmenter.feed("the difference between", timestamp=11.0)
        assert res2 is None

        res3 = segmenter.feed("process and thread?", timestamp=12.0)
        assert res3 is None

        # After gap > 2.5s, next fragment triggers flush of previous question
        res4 = segmenter.feed("Next question.", timestamp=15.0)
        assert res4 == "What is the difference between process and thread?"

    def test_timeout_check(self):
        segmenter = QuestionSegmenter(timeout_threshold=2.5)
        segmenter.feed("Can you describe", timestamp=5.0)
        segmenter.feed("your recent project?", timestamp=6.0)

        # Before timeout
        assert segmenter.check_timeout(current_timestamp=7.0) is None

        # At or after timeout (6.0 + 2.5 = 8.5)
        completed = segmenter.check_timeout(current_timestamp=8.6)
        assert completed == "Can you describe your recent project?"
        # Subsequent check should return None
        assert segmenter.check_timeout(current_timestamp=9.0) is None

    def test_flush(self):
        segmenter = QuestionSegmenter(timeout_threshold=2.5)
        segmenter.feed("Write a function to reverse a string.", timestamp=1.0)
        flushed = segmenter.flush()
        assert flushed == "Write a function to reverse a string."
        assert segmenter.flush() is None

    def test_reset(self):
        segmenter = QuestionSegmenter(timeout_threshold=2.5)
        segmenter.feed("Fragment 1", timestamp=1.0)
        segmenter.reset()
        assert segmenter.flush() is None

    def test_empty_feed_checks_timeout(self):
        segmenter = QuestionSegmenter(timeout_threshold=2.5)
        segmenter.feed("Hello there", timestamp=1.0)
        res = segmenter.feed("", timestamp=4.0)
        assert res == "Hello there"
