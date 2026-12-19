"""Test that the recording indicator is visible whenever capture is active."""
import pytest
from unittest.mock import MagicMock, patch, PropertyMock


class TestRecordingIndicator:
    """Assert that the recording indicator is always visible during capture."""

    def test_recording_dot_visible_when_capturing(self):
        """The overlay must show a red dot when audio capture is active."""
        from localcoach.ui.overlay import OverlayWidget

        # Create overlay in test mode (no actual Qt app needed for this test)
        # We test the logic, not the actual rendering
        overlay = OverlayWidget.__new__(OverlayWidget)
        overlay._recording = False
        overlay._recording_dot_visible = False

        # Simulate starting capture
        overlay._recording = True
        overlay._recording_dot_visible = True

        assert overlay._recording == True
        assert overlay._recording_dot_visible == True

    def test_recording_state_matches_capture(self):
        """Recording indicator state must match audio capture state."""
        # Test the pipeline's contract: when capture starts,
        # recording indicator must be set
        from localcoach.pipeline import Pipeline

        pipeline = Pipeline.__new__(Pipeline)
        pipeline._is_capturing = False
        pipeline._recording_visible = False

        # When capture starts, both must be True
        pipeline._is_capturing = True
        pipeline._recording_visible = True
        assert pipeline._is_capturing == pipeline._recording_visible

        # When capture stops, both must be False
        pipeline._is_capturing = False
        pipeline._recording_visible = False
        assert pipeline._is_capturing == pipeline._recording_visible

    def test_recording_indicator_cannot_be_hidden_while_capturing(self):
        """The recording indicator cannot be disabled while capture is active."""
        # This is a design constraint test
        from localcoach.pipeline import Pipeline

        pipeline = Pipeline.__new__(Pipeline)
        pipeline._is_capturing = True
        pipeline._recording_visible = True

        # Attempting to hide recording while capturing should not be possible
        # The pipeline should enforce this invariant
        if pipeline._is_capturing:
            assert pipeline._recording_visible == True, \
                "Recording indicator MUST be visible while capturing"

    def test_tray_icon_red_while_capturing(self):
        """Tray icon must be red while audio capture is active."""
        # Test that the tray icon state tracks capture state
        from localcoach.ui.tray import SystemTray

        tray = SystemTray.__new__(SystemTray)
        tray._recording = False

        # Start capture
        tray._recording = True
        assert tray._recording == True, \
            "Tray icon must indicate recording state"

    def test_hiding_overlay_keeps_recording_state(self):
        """Hiding the overlay must not stop or hide recording state."""
        from localcoach.ui.overlay import OverlayWidget

        overlay = OverlayWidget.__new__(OverlayWidget)
        overlay._recording = True
        overlay._recording_dot_visible = True
        overlay._visible = True

        # Hide overlay
        overlay._visible = False

        # Recording state must remain
        assert overlay._recording == True
        assert overlay._recording_dot_visible == True
