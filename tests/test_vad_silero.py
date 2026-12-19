"""Unit tests for SileroVAD and SpeechSegmenter."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

from localcoach.vad.silero_vad import (
    SileroVAD,
    SpeechSegmenter,
    DEFAULT_SAMPLE_RATE,
    DEFAULT_WINDOW_SIZE,
    DEFAULT_THRESHOLD,
)


class TestSileroVADUnit:
    """Unit tests for SileroVAD."""

    def test_default_initialization(self, tmp_path: Path):
        model_file = tmp_path / "dummy_vad.onnx"
        model_file.write_bytes(b"dummy")

        with patch("onnxruntime.InferenceSession") as mock_sess_cls:
            mock_sess = MagicMock()
            inp_input = MagicMock()
            inp_input.name = "input"
            inp_input.shape = [1, 512]
            inp_sr = MagicMock()
            inp_sr.name = "sr"
            inp_sr.shape = []
            inp_h = MagicMock()
            inp_h.name = "h"
            inp_c = MagicMock()
            inp_c.name = "c"
            mock_sess.get_inputs.return_value = [inp_input, inp_sr, inp_h, inp_c]
            mock_sess_cls.return_value = mock_sess

            vad = SileroVAD(model_path=model_file)
            assert vad.threshold == DEFAULT_THRESHOLD
            assert vad.sample_rate == DEFAULT_SAMPLE_RATE
            assert vad.window_size == DEFAULT_WINDOW_SIZE
            assert vad.model_path == model_file
            assert vad._h.shape == (2, 1, 64)
            assert vad._c.shape == (2, 1, 64)

    def test_is_speech_detection(self, tmp_path: Path):
        model_file = tmp_path / "dummy_vad.onnx"
        model_file.write_bytes(b"dummy")

        with patch("onnxruntime.InferenceSession") as mock_sess_cls:
            mock_sess = MagicMock()
            inp_input = MagicMock()
            inp_input.name = "input"
            inp_input.shape = [1, 512]   # fixed-window v4 model: [batch, window]
            inp_sr = MagicMock()
            inp_sr.name = "sr"
            inp_sr.shape = []
            inp_h = MagicMock()
            inp_h.name = "h"
            inp_c = MagicMock()
            inp_c.name = "c"
            mock_sess.get_inputs.return_value = [inp_input, inp_sr, inp_h, inp_c]

            # Return speech prob 0.8, hn, cn
            out_prob = np.array([[0.8]], dtype=np.float32)
            out_hn = np.ones((2, 1, 64), dtype=np.float32) * 0.1
            out_cn = np.ones((2, 1, 64), dtype=np.float32) * 0.2
            mock_sess.run.return_value = [out_prob, out_hn, out_cn]
            mock_sess_cls.return_value = mock_sess

            vad = SileroVAD(threshold=0.5, model_path=model_file)
            chunk = np.zeros(512, dtype=np.float32)

            assert vad.is_speech(chunk) is True
            np.testing.assert_allclose(vad._h, out_hn)
            np.testing.assert_allclose(vad._c, out_cn)

            # Test reset
            vad.reset()
            np.testing.assert_allclose(vad._h, np.zeros((2, 1, 64), dtype=np.float32))
            np.testing.assert_allclose(vad._c, np.zeros((2, 1, 64), dtype=np.float32))

            # Return silence prob 0.2
            mock_sess.run.return_value = [np.array([[0.2]], dtype=np.float32), out_hn, out_cn]
            assert vad.is_speech(chunk) is False

    def test_invalid_chunk_size(self, tmp_path: Path):
        model_file = tmp_path / "dummy_vad.onnx"
        model_file.write_bytes(b"dummy")

        with patch("onnxruntime.InferenceSession") as mock_sess_cls:
            mock_sess = MagicMock()
            inp_input = MagicMock()
            inp_input.name = "input"
            inp_input.shape = [1, 512]   # fixed-window: exactly 512 samples required
            mock_sess.get_inputs.return_value = [inp_input]
            mock_sess_cls.return_value = mock_sess

            vad = SileroVAD(model_path=model_file)
            with pytest.raises(ValueError, match="audio_chunk must have exactly 512 samples"):
                vad.is_speech(np.zeros(256, dtype=np.float32))

    def test_v5_model_compatibility(self, tmp_path: Path):
        model_file = tmp_path / "dummy_vad.onnx"
        model_file.write_bytes(b"dummy")

        with patch("onnxruntime.InferenceSession") as mock_sess_cls:
            mock_sess = MagicMock()
            inp_input = MagicMock()
            inp_input.name = "input"
            inp_input.shape = [None, None]   # dynamic-length v5 model
            inp_sr = MagicMock()
            inp_sr.name = "sr"
            inp_sr.shape = [1]
            inp_state = MagicMock()
            inp_state.name = "state"
            inp_state.shape = [2, 1, 128]
            mock_sess.get_inputs.return_value = [inp_input, inp_sr, inp_state]

            # Return speech prob and state
            out_prob = np.array([[0.95]], dtype=np.float32)
            out_state = np.ones((2, 1, 128), dtype=np.float32) * 0.5
            mock_sess.run.return_value = [out_prob, out_state]
            mock_sess_cls.return_value = mock_sess

            vad = SileroVAD(threshold=0.5, model_path=model_file)
            chunk = np.zeros(512, dtype=np.float32)
            assert vad.is_speech(chunk) is True
            np.testing.assert_allclose(vad._h, np.ones((2, 1, 64), dtype=np.float32) * 0.5)
            np.testing.assert_allclose(vad._c, np.ones((2, 1, 64), dtype=np.float32) * 0.5)
