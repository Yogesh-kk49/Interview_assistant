"""Tests for the ThinkFilter streaming filter."""
import pytest
from localcoach.llm.think_filter import ThinkFilter


class TestThinkFilter:
    """Test ThinkFilter strips <think>...</think> blocks from streaming text."""

    def setup_method(self):
        self.f = ThinkFilter()

    def test_no_think_tags(self):
        assert self.f.feed("just text") == "just text"

    def test_simple_think_block(self):
        result = self.f.feed("Hello <think>reasoning</think> world")
        assert result == "Hello  world"

    def test_think_at_start(self):
        result = self.f.feed("<think>all thinking</think>answer")
        assert result == "answer"

    def test_split_open_tag(self):
        r1 = self.f.feed("Hello <thi")
        r2 = self.f.feed("nk>stuff</think> world")
        assert r1 + r2 == "Hello  world"

    def test_split_close_tag(self):
        r1 = self.f.feed("<think>stuff</thi")
        r2 = self.f.feed("nk>answer")
        assert r1 + r2 == "answer"

    def test_multiple_think_blocks(self):
        result = self.f.feed("a<think>x</think>b<think>y</think>c")
        assert result == "abc"

    def test_partial_less_than_not_tag(self):
        result = self.f.feed("5 < 10")
        # Should eventually output "5 < 10" (maybe after flushing pending)
        pending = self.f.get_pending()
        assert (result + pending).strip() == "5 < 10"

    def test_empty_think_block(self):
        result = self.f.feed("<think></think>answer")
        assert result == "answer"

    def test_streaming_chunks_character_by_character(self):
        text = "Hi <think>secret</think> there"
        result = ""
        for ch in text:
            result += self.f.feed(ch)
        result += self.f.get_pending()
        assert result == "Hi  there"

    def test_think_tag_split_across_many_chunks(self):
        chunks = ["<", "t", "h", "i", "n", "k", ">", "hidden", "<", "/", "t", "h", "i", "n", "k", ">", "visible"]
        result = ""
        for ch in chunks:
            result += self.f.feed(ch)
        result += self.f.get_pending()
        assert result == "visible"

    def test_reset(self):
        self.f.feed("<think>start")
        self.f.reset()
        result = self.f.feed("clean text")
        assert result == "clean text"

    def test_only_thinking(self):
        """Stream that contains only thinking - should return empty."""
        result = self.f.feed("<think>all reasoning no answer</think>")
        assert result == ""

    def test_multiline_think_block(self):
        result = self.f.feed("<think>\nStep 1: think\nStep 2: more\n</think>The answer is 42.")
        assert result == "The answer is 42."

    def test_close_tag_split_at_slash(self):
        r1 = self.f.feed("<think>content<")
        r2 = self.f.feed("/think>after")
        assert r1 + r2 == "after"

    def test_nested_angle_brackets_in_think(self):
        result = self.f.feed("<think>if x < 5 then y > 3</think>answer")
        assert result == "answer"

    def test_incomplete_tag_at_end(self):
        """A '<' at the very end that isn't a tag."""
        result = self.f.feed("test <")
        pending = self.f.get_pending()
        assert (result + pending).strip() == "test <"

    def test_false_tag_start(self):
        """'<thin' that turns out not to be <think>"""
        result = self.f.feed("<thin> not a tag")
        pending = self.f.get_pending()
        assert "not a tag" in (result + pending)
