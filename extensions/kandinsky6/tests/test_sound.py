"""Sound of extended videos (CPU only). Needs torch and diffusers, so it runs in the extension's image:
    docker run --rm --entrypoint python -v ./extensions/kandinsky6:/ext:ro imagegen-kandinsky6:latest -m pytest /ext/tests
and is skipped elsewhere."""

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_ext import server  # noqa: E402

RATE = 24000


def _tone(seconds: float, freq: float) -> "torch.Tensor":
    t = torch.arange(int(seconds * RATE), dtype=torch.float32) / RATE
    return 0.3 * torch.sin(2 * torch.pi * freq * t)


def test_join_mono_new_part_to_a_stereo_source():
    """The pipeline gives mono (samples,); a video read back from an MP4 gives (2, samples)."""
    old, new = _tone(1.0, 220), _tone(0.5, 440)
    joined = server._join_sound(torch.stack([old, old]), new)
    assert joined.shape == (old.numel() + new.numel(),)
    assert torch.allclose(joined[: old.numel()], old)
    assert torch.equal(joined[old.numel():], new)


def test_join_keeps_mono_and_2d_new_parts():
    old, new = _tone(0.2, 220), _tone(0.2, 440)
    assert server._join_sound(old, new).shape == (old.numel() + new.numel(),)
    assert server._join_sound(old[None], torch.stack([new, new])).shape == (old.numel() + new.numel(),)


def test_extended_sound_is_written_at_its_own_length(tmp_path, monkeypatch):
    """Save a clip, read it back, join a new part and save again: the sound must last as long as the frames."""
    monkeypatch.setattr(server, "OUTPUTS", tmp_path)
    frames = [Image.new("RGB", (64, 64), (i * 10, 0, 0)) for i in range(server.FPS)]  # 1 s
    rel, _, _ = server._save(frames, _tone(1.0, 220), RATE)
    old_frames, old_sound, rate = server._read_video(rel)
    assert rate == RATE and old_sound.dim() == 2
    joined = server._join_sound(old_sound, _tone(1.0, 440))
    rel2, _, _ = server._save(old_frames + frames, joined, RATE)
    _, sound, _ = server._read_video(rel2)
    seconds = sound.shape[-1] / RATE
    assert abs(seconds - 2.0) < 0.15, seconds  # AAC adds a little padding; a doubled track would be ~4 s
    # the second half is the new 440 Hz part, not a copy of the first
    half = sound.mean(0)[int(1.1 * RATE): int(1.9 * RATE)].numpy()
    peak_hz = np.argmax(np.abs(np.fft.rfft(half))) * RATE / half.size
    assert abs(peak_hz - 440) < 10, peak_hz
