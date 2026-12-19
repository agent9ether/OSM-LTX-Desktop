"""OSM: levelling the sound of ComfyUI clips (services/features/video/audio_level.py)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np

from services.features.video.audio_level import level_clip_audio
from services.ffmpeg import run_ffmpeg


def _clip(path: Path, audio: str, seconds: float = 2.0) -> Path:
    """A small MP4: a test picture and the lavfi audio source ``audio``."""
    run_ffmpeg([
        "-y", "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=24:duration={seconds}",
        "-f", "lavfi", "-i", audio, "-t", str(seconds), "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-ar", "48000", str(path),
    ])
    return path


def _loudness(path: Path) -> tuple[float, float]:
    """Integrated loudness (LUFS) and true peak (dBTP), measured with ffmpeg's ebur128."""
    text = run_ffmpeg(["-i", str(path), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"]).stderr.decode()
    loud = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", text.split("Summary:")[-1])
    peak = re.search(r"Peak:\s*(-?[\d.]+|-inf)\s*dBFS", text.split("Summary:")[-1])
    assert loud and peak, text[-500:]
    return float(loud.group(1)), float("-inf") if peak.group(1) == "-inf" else float(peak.group(1))


def _samples(path: Path) -> np.ndarray:
    raw = run_ffmpeg(["-i", str(path), "-vn", "-ac", "1", "-ar", "48000", "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, np.float32)


def _band_db(samples: np.ndarray, low: float, high: float) -> float:
    spectrum = np.abs(np.fft.rfft(samples)) ** 2
    freqs = np.fft.rfftfreq(len(samples), 1 / 48000)
    return 10 * np.log10(spectrum[(freqs >= low) & (freqs < high)].sum() + 1e-20)


def _video_md5(path: Path) -> str:
    return run_ffmpeg(["-i", str(path), "-map", "0:v", "-c", "copy", "-f", "md5", "-"]).stdout.decode().strip()


def _durations(path: Path) -> tuple[float, float]:
    import av

    with av.open(str(path)) as container:
        video, audio = container.streams.video[0], container.streams.audio[0]
        assert video.duration is not None and audio.duration is not None
        return float(video.duration * video.time_base), float(audio.duration * audio.time_base)


def test_a_hot_clip_comes_down_to_about_minus_16_lufs_with_peaks_under_the_ceiling(tmp_path: Path) -> None:
    """Bug: a hot clip (peaks over 0 dB) is saved still too loud and cracks speakers."""
    clip = _clip(tmp_path / "hot.mp4", "sine=f=440:sample_rate=48000,volume=11")
    before = _loudness(clip)
    assert before[0] > -6 and before[1] > 0, before
    assert level_clip_audio(str(clip))
    loudness, peak = _loudness(clip)
    assert -17.0 <= loudness <= -15.0
    assert peak < -1.5


def test_a_near_silent_clip_is_not_turned_up(tmp_path: Path) -> None:
    """Bug: a near-silent clip is boosted to the target and its noise becomes hiss."""
    clip = _clip(tmp_path / "quiet.mp4", "anoisesrc=color=white:amplitude=0.001:sample_rate=48000")
    before, _ = _loudness(clip)
    level_clip_audio(str(clip))
    after, _ = _loudness(clip)
    assert after <= before + 0.5


def test_a_quiet_clip_with_one_loud_spike_gets_the_spike_under_the_ceiling(tmp_path: Path) -> None:
    """Bug: only loudness is checked, so a quiet clip with a hot spike keeps the spike over the ceiling."""
    clip = _clip(tmp_path / "spike.mp4",
                 "aevalsrc='0.003*sin(2*PI*440*t)+if(between(t\\,1\\,1.003)\\,1.8*sin(2*PI*1000*t)\\,0)':s=48000:d=2")
    loudness, peak = _loudness(clip)
    # Quieter than the target, so the loudness rule alone would leave it; only the spike is over the ceiling.
    assert loudness < -18 and peak > -1.5, (loudness, peak)
    level_clip_audio(str(clip))
    assert _loudness(clip)[1] < -1.5


def test_rumble_under_80_hz_is_cut(tmp_path: Path) -> None:
    """Bug: low rumble is left in and pushes the speaker cones."""
    clip = _clip(tmp_path / "rumble.mp4", "aevalsrc='0.2*sin(2*PI*35*t)+0.2*sin(2*PI*1000*t)':s=48000:d=2")
    before = _samples(clip)
    level_clip_audio(str(clip))
    after = _samples(clip)
    rumble_drop = _band_db(before, 25, 45) - _band_db(after, 25, 45)
    voice_drop = _band_db(before, 900, 1100) - _band_db(after, 900, 1100)
    assert rumble_drop - voice_drop >= 9.0


def test_the_picture_is_copied_not_re_encoded(tmp_path: Path) -> None:
    """Bug: the picture is re-encoded (quality lost) when only the sound should change."""
    clip = _clip(tmp_path / "picture.mp4", "sine=f=440:sample_rate=48000,volume=8")
    before = _video_md5(clip)
    assert level_clip_audio(str(clip))
    assert _video_md5(clip) == before


def test_the_clip_keeps_its_length_and_the_sound_stays_with_the_picture(tmp_path: Path) -> None:
    """Bug: levelling pads, trims or shifts the sound, so it drifts from the picture."""
    clip = _clip(tmp_path / "sync.mp4", "sine=f=440:sample_rate=48000,volume=8", seconds=3.0)
    video_before, audio_before = _durations(clip)
    assert level_clip_audio(str(clip))
    video_after, audio_after = _durations(clip)
    assert abs(video_after - video_before) < 0.01
    assert abs(audio_after - audio_before) < 0.05
    assert abs(audio_after - video_after) < 0.1


def test_a_clip_that_cannot_be_levelled_is_kept_as_made(tmp_path: Path) -> None:
    """Bug: a levelling failure loses or damages the finished clip."""
    folder = tmp_path / "clip"
    folder.mkdir()
    broken = folder / "broken.mp4"
    broken.write_bytes(b"not really a video")
    digest = hashlib.sha256(broken.read_bytes()).hexdigest()
    assert level_clip_audio(str(broken)) is False
    assert hashlib.sha256(broken.read_bytes()).hexdigest() == digest
    assert [p.name for p in folder.iterdir()] == ["broken.mp4"]
