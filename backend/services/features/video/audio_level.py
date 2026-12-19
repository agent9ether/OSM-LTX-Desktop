"""OSM: level the sound of a ComfyUI video clip after download.

LTX multi-subject reference and H3 hand back their sound far too hot (about -9 to -12 LUFS with
peaks at or over full scale), which cracks speakers. This turns a clip down to about -16 LUFS and
keeps its true peak under the ceiling, and cuts rumble below 80 Hz. It never turns a clip up: a
near-silent clip would only have its noise raised into hiss. The picture is copied untouched.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

from services.ffmpeg import FFMPEG_PROTOCOL_WHITELIST, run_ffmpeg

logger = logging.getLogger(__name__)

TARGET_LUFS = -16.0
# The measured ceiling sits under -1.5 dBTP: the AAC re-encode can add a few tenths of a dB.
PEAK_CEILING_DBTP = -2.0
HIGHPASS_HZ = 80
AUDIO_BITRATE = "192k"

_SUMMARY_I = re.compile(r"Integrated loudness:\s*\n\s*I:\s*(-?[\d.]+|-inf)\s*LUFS")
_SUMMARY_PEAK = re.compile(r"True peak:\s*\n\s*Peak:\s*(-?[\d.]+|-inf)\s*dBFS")


def _measure(path: Path) -> tuple[float, float] | None:
    """Integrated loudness (LUFS) and true peak (dBTP) after the rumble cut. None: the file has no sound."""
    done = run_ffmpeg([
        "-protocol_whitelist", FFMPEG_PROTOCOL_WHITELIST, "-i", str(path), "-vn", "-map", "0:a:0?",
        "-af", f"highpass=f={HIGHPASS_HZ},ebur128=peak=true", "-f", "null", "-",
    ])
    text = done.stderr.decode("utf-8", "replace")
    loud, peak = _SUMMARY_I.search(text), _SUMMARY_PEAK.search(text)
    if loud is None or peak is None:
        return None
    return _db(loud.group(1)), _db(peak.group(1))


def _db(value: str) -> float:
    return float("-inf") if value == "-inf" else float(value)


def level_gain_db(loudness_lufs: float, peak_dbtp: float) -> float:
    """The gain to apply: down to the target loudness and under the peak ceiling, never up."""
    gain = 0.0
    if loudness_lufs != float("-inf"):
        gain = min(gain, TARGET_LUFS - loudness_lufs)
    if peak_dbtp != float("-inf"):
        gain = min(gain, PEAK_CEILING_DBTP - peak_dbtp)
    return gain


def level_clip_audio(path: str) -> bool:
    """Level the clip's sound in place. False when it was left as it was (no sound, or ffmpeg failed);
    a finished clip is never lost to this step."""
    src = Path(path)
    tmp = src.with_name(src.stem + ".leveling" + src.suffix)
    try:
        measured = _measure(src)
        if measured is None:
            return False
        gain = level_gain_db(*measured)
        run_ffmpeg([
            "-y", "-protocol_whitelist", FFMPEG_PROTOCOL_WHITELIST, "-i", str(src), "-map", "0",
            "-c:v", "copy", "-af", f"highpass=f={HIGHPASS_HZ},volume={gain:.2f}dB",
            "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-movflags", "+faststart", str(tmp),
        ])
        os.replace(tmp, src)
        logger.info("Levelled clip sound: %.1f LUFS, peak %.1f dBTP, gain %.1f dB", measured[0], measured[1], gain)
        return True
    except Exception as exc:  # noqa: BLE001 - keep the clip whatever went wrong
        logger.warning("Could not level the clip's sound, keeping it as made: %s", exc)
        tmp.unlink(missing_ok=True)
        return False
