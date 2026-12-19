"""Tests for hotkey configuration parsing."""
import pytest
from localcoach.constants import DEFAULT_HOTKEYS


class TestHotkeyConfigParsing:
    """Test parsing of hotkey configuration strings."""

    def test_default_hotkeys_exist(self):
        """All required hotkey actions should have defaults."""
        required_actions = [
            "toggle_listening",
            "answer_last",
            "shorter",
            "longer",
            "clear",
            "show_hide_overlay",
            "click_through",
        ]
        for action in required_actions:
            assert action in DEFAULT_HOTKEYS, f"Missing default hotkey for {action}"

    def test_default_hotkey_format(self):
        """Each hotkey should be a string like 'ctrl+alt+space'."""
        for action, combo in DEFAULT_HOTKEYS.items():
            assert isinstance(combo, str), f"{action} hotkey should be a string"
            parts = combo.lower().split("+")
            assert len(parts) >= 2, f"{action} hotkey should have modifiers: {combo}"

    def test_default_hotkeys_unique(self):
        """All default hotkeys should be unique."""
        values = list(DEFAULT_HOTKEYS.values())
        assert len(values) == len(set(v.lower() for v in values)), \
            "Duplicate hotkey assignments found"

    def test_parse_hotkey_components(self):
        """Test parsing a hotkey string into modifiers and key."""
        from localcoach.ui.hotkeys import parse_hotkey

        modifiers, key = parse_hotkey("ctrl+alt+space")
        assert "ctrl" in modifiers or "control" in modifiers
        assert "alt" in modifiers
        assert key.lower() == "space"

    def test_parse_hotkey_single_modifier(self):
        from localcoach.ui.hotkeys import parse_hotkey

        modifiers, key = parse_hotkey("ctrl+a")
        assert "ctrl" in modifiers or "control" in modifiers
        assert key.lower() == "a"

    def test_parse_hotkey_case_insensitive(self):
        from localcoach.ui.hotkeys import parse_hotkey

        mod1, key1 = parse_hotkey("Ctrl+Alt+Space")
        mod2, key2 = parse_hotkey("ctrl+alt+space")
        assert mod1 == mod2
        assert key1 == key2

    def test_parse_hotkey_with_shift(self):
        from localcoach.ui.hotkeys import parse_hotkey

        modifiers, key = parse_hotkey("ctrl+shift+f1")
        assert "shift" in modifiers
        assert key.lower() == "f1"

    def test_parse_invalid_hotkey(self):
        from localcoach.ui.hotkeys import parse_hotkey

        # Single key with no modifier should still parse
        modifiers, key = parse_hotkey("f1")
        assert len(modifiers) == 0
        assert key.lower() == "f1"

    def test_default_toggle_listening(self):
        assert DEFAULT_HOTKEYS["toggle_listening"].lower() == "ctrl+shift+space"

    def test_default_answer_last(self):
        assert DEFAULT_HOTKEYS["answer_last"].lower() == "ctrl+alt+a"

    def test_default_shorter(self):
        assert DEFAULT_HOTKEYS["shorter"].lower() == "ctrl+alt+s"

    def test_default_longer(self):
        assert DEFAULT_HOTKEYS["longer"].lower() == "ctrl+alt+l"

    def test_default_clear(self):
        assert DEFAULT_HOTKEYS["clear"].lower() == "ctrl+alt+c"
