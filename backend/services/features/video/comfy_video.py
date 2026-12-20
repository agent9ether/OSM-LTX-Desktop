"""Video Studio: video models that run on the user's ComfyUI (Wan 2.1/2.2 and MiniMax H3).

OSM: OSM itself renders LTX only. Wan and H3 live in ComfyUI's model folders. This executor builds
the matching workflow, queues it on ComfyUI, follows it and downloads the MP4 into the output slot.

These models are big next to the PC's RAM, so a job checks free RAM before it starts and cancels
itself when RAM runs low, instead of letting the PC freeze. Afterwards ComfyUI keeps its models, frees
them with the osm_free_vram add-on, or restarts, as Settings say: never an "unload", which copies each
model into RAM first.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from api_types import (
    ComfyVideoFamily,
    ComfyVideoFamilyDefaults,
    ComfyVideoInputRule,
    ComfyVideoInputs,
    ComfyVideoModelEntry,
    ComfyVideoModelSource,
    ComfyVideoParams,
)
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError
from services.comfyui.comfyui_client import ComfyRun, ComfyUIClient, ComfyUIError
from services.comfyui.graph import Graph, GraphBuilder, output
from services.features.video.audio_level import level_clip_audio
from services.features.video.image_to_video import AssetResolver
from services.features.video.job_common import model_from_spec, require_existing_asset
from services.features.video.text_to_video import VIDEO_OUTPUT_PLAN
from services.generation_queue.sessions import JobSession
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.records import GenerationRecord

logger = logging.getLogger(__name__)

FEATURE = "comfy-video"
COMFYUI_UNAVAILABLE = "COMFYUI_UNAVAILABLE"
COMFYUI_FAILED = "COMFYUI_FAILED"
COMFYUI_LOW_MEMORY = "COMFYUI_LOW_MEMORY"
_SUPPORTED_CONTRACT_VERSION = 1
# RAM is checked this often while a job runs; ComfyUI's status every STATUS_EVERY checks.
RAM_CHECK_SECONDS = 0.5
STATUS_EVERY = 4
# A first load of a 14B model from disk takes minutes, and ComfyUI answers late meanwhile.
UNANSWERED_LIMIT_SECONDS = 600.0
# Below this much free RAM the PC is about to freeze: the job cancels itself.
RAM_FLOOR_GB = 4.0
# OSM: a clip on the model ComfyUI still holds from the last clip needs only running room above the floor.
REUSE_MARGIN_GB = 6.0
# ...as long as free RAM has not dropped by more than this since that clip (else something else took it).
REUSE_DROP_GB = 2.0
# After ComfyUI frees its models, Windows returns the RAM over a few seconds: re-check this often, this many times.
ROOM_WAIT_SECONDS = 2.0
ROOM_WAIT_TRIES = 15
OUTPUT_PREFIX = "OSM/video"

WAN_TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
WAN21_VAE = "wan_2.1_vae.safetensors"
WAN22_VAE = "wan2.2_vae.safetensors"
WAN_CLIP_VISION = "clip_vision_h.safetensors"
H3_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int4_convrot.safetensors"
H3_VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
H3_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
# H3's text encoder goes on the second card: with it beside H3 on one card, RAM ran out.
H3_ENCODER_DEVICE = "gpu:1"
# Wan's text encoder also goes on the second card, so it never waits in RAM beside a 14B model.
WAN_ENCODER_DEVICE = "gpu:1"
# OSM: LTX 2.5 multi-subject reference (Licon MSR LoRA, ComfyUI-LTX2.5-MSR nodes).
LTX_TEXT_ENCODER = "gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LTX_VIDEO_VAE = "ltx-2.5-video-vae-conv-bf16.safetensors"
LTX_AUDIO_VAE = "ltx-2.5-audio-vae-bf16.safetensors"
# Gemma goes on the second card, like the other text encoders, so it never waits beside the 22B model.
LTX_ENCODER_DEVICE = "gpu:1"
MSR_GUIDE_NODE = "ComfyUILTX25MSRMultiReferenceGuide"
MSR_LORA_NODE = "ComfyUILTX25MSRICLoRALoader"
# The distilled model's 8-step schedule from the MSR sample workflow (stage 1).
LTX_DISTILLED_SIGMAS = "1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0"
# References fill these MSR guide inputs in order.
MSR_SLOTS = ("pic1", "pic2", "pic3", "pic4", "background")
# OSM: the voice inputs of the guide, for pic1 and pic2 (the MSR V2 LoRA carries the audio slots).
MSR_VOICE_SLOTS = ("audio_ref1", "audio_ref2")
LTX_DEFAULT_NEGATIVE = "subtitles, watermark, text, worst quality, blurry, jittery, distorted, inconsistent appearance"
WAN_DEFAULT_NEGATIVE = (
    "blurry, low quality, static, still frame, deformed, distorted, disfigured, extra fingers, "
    "bad hands, bad anatomy, watermark, text, subtitles"
)

# Not plain text/image-to-video: motion transfer, sound-to-video, editing and talking heads.
_SPECIAL_PURPOSE = re.compile(r"animate|s2v|vace|infinite|ltx|acestep|flux|qwen|klein|z_image", re.IGNORECASE)
# Speed LoRAs: "fast" applies them, so they are not offered as style LoRAs.
_SPEED_LORA = re.compile(r"lightx2v|dmad|\dstep|distill|turbo", re.IGNORECASE)
_VIDEO_LORA = re.compile(r"wan|h3|minimax|ref2v", re.IGNORECASE)


@dataclass(frozen=True)
class _FamilyInfo:
    label: str
    width: int
    height: int
    fps: int
    seconds: float
    max_seconds: float
    steps: int
    cfg: float
    fast_steps: int
    start_frame: ComfyVideoInputRule
    references: ComfyVideoInputRule
    uses_negative: bool
    has_audio: bool
    max_references: int = 3
    # OSM: the last slot takes a place picture of its own (`background`).
    background_slot: bool = False
    # OSM: the first this-many subjects can each be given a voice (audio_ref1, audio_ref2).
    voice_slots: int = 0


FAMILIES: Mapping[ComfyVideoFamily, _FamilyInfo] = {
    # OSM: up to 15 s (a 15 s dialogue take ran with OSM open, lowest free RAM 5.6 GB). Fast: 4 steps, as the
    # DMAD LoRA is trained; a 15 s clip at 4 steps matched 6 steps on the same seed and took 514 s, not 775 s.
    "h3": _FamilyInfo("MiniMax H3 (picture and sound)", 544, 960, 24, 5.2, 15.0, 6, 1.0, 4, "optional", "required", False, True,
                      voice_slots=3),
    "wan22-i2v": _FamilyInfo("Wan 2.2 image-to-video 14B", 832, 480, 16, 5.0, 7.5, 20, 3.5, 4, "required", "none", True, False),
    "wan22-t2v": _FamilyInfo("Wan 2.2 text-to-video 14B", 832, 480, 16, 5.0, 7.5, 20, 4.0, 4, "none", "none", True, False),
    "wan22-ti2v": _FamilyInfo("Wan 2.2 TI2V 5B", 1280, 704, 24, 5.0, 5.0, 20, 5.0, 4, "optional", "none", True, False),
    "wan21-i2v": _FamilyInfo("Wan 2.1 image-to-video 480p 14B", 832, 480, 16, 5.0, 7.5, 20, 5.0, 4, "required", "none", True, False),
    "wan21-t2v": _FamilyInfo("Wan 2.1 text-to-video 14B", 832, 480, 16, 5.0, 7.5, 25, 6.0, 4, "none", "none", True, False),
    # OSM: the distilled 22B model runs its fixed 8-step schedule at cfg 1, with sound.
    "ltx25-msr": _FamilyInfo("LTX 2.5 multi-subject reference (picture and sound)", 832, 480, 24, 5.0, 10.0, 8, 1.0, 8,
                             "none", "required", True, True, max_references=len(MSR_SLOTS), background_slot=True,
                             voice_slots=len(MSR_VOICE_SLOTS)),
}

# Free RAM (GB) a job needs before it starts, measured on a 48 GB PC with OSM open (~30 GB free).
# ComfyUI (run with --disable-mmap) reads a .safetensors model whole into RAM while loading it, so a
# 14B model and its text encoder need more than such a PC has free; GGUF files are mapped from disk.
# Measured 2026-12-14, lowest free RAM from 30 GB: H3 Q5 12 GB, Wan 2.1 T2V Q4 + speed LoRA 18.7 GB,
# Wan 2.2 I2V Q4 pair 8.6 GB (the high-noise expert waits in RAM while the low-noise one runs); the
# Wan 2.2 Q6 pair ran out. Figures keep a 4 GB margin.
_RAM_SAFETENSORS: Mapping[ComfyVideoFamily, float] = {
    "h3": 40.0, "wan22-i2v": 40.0, "wan22-t2v": 40.0, "wan22-ti2v": 24.0, "wan21-i2v": 36.0, "wan21-t2v": 36.0,
    "ltx25-msr": 40.0,
}
# For a GGUF file at the quality in brackets; each bit above it costs about this much per model file.
_RAM_GGUF: Mapping[ComfyVideoFamily, tuple[float, int, float]] = {
    "h3": (22.0, 5, 1.6),
    "wan22-i2v": (26.0, 4, 3.0),
    "wan22-t2v": (26.0, 4, 3.0),
    "wan22-ti2v": (16.0, 4, 0.6),
    "wan21-i2v": (18.0, 4, 1.6),
    "wan21-t2v": (18.0, 4, 1.6),
    # OSM: measured 2026-12-17 with OSM open: Q5_K_M lowest free RAM fell by 19.2 GB, Q6_K by 22.8 GB.
    "ltx25-msr": (23.0, 5, 4.0),
}
_GGUF_BITS = re.compile(r"(?:^|[^a-z0-9])(?:i?q|f)(\d{1,2})(?:_|$|[^a-z0-9])", re.IGNORECASE)


# OSM: extra RAM per second past the family's default length. Measured for H3 Q5 with OSM open:
# 5.2 s used about 18 GB, 15 s about 21.3 GB (0.34 GB/s); 0.6 keeps the 4 GB floor out of reach.
_RAM_PER_EXTRA_SECOND: Mapping[ComfyVideoFamily, float] = {"h3": 0.6}


def min_free_ram_gb(
    family: ComfyVideoFamily, source: ComfyVideoModelSource, name: str = "", seconds: float | None = None
) -> float:
    """Free RAM a job needs to start; ``seconds`` omitted means the family's default length."""
    if source != "unet_gguf":
        need = _RAM_SAFETENSORS[family]
    else:
        base, base_bits, per_bit = _RAM_GGUF[family]
        found = _GGUF_BITS.search(_label(name))
        bits = int(found.group(1)) if found else base_bits
        need = base + max(0, bits - base_bits) * per_bit
    extra = max(0.0, (seconds or FAMILIES[family].seconds) - FAMILIES[family].seconds)
    return need + extra * _RAM_PER_EXTRA_SECOND.get(family, 0.0)


def family_of(name: str) -> ComfyVideoFamily | None:
    """The video family a ComfyUI model file belongs to, from its name. None: not one OSM runs."""
    lower = name.lower().replace("\\", "/").rsplit("/", 1)[-1]
    # OSM: the LTX 2.5 22B distilled model, for multi-subject reference (shown once ComfyUI can run it).
    if re.search(r"ltx[-_ ]?2[._]?5", lower) and "22b" in lower and "distilled" in lower and "upscal" not in lower:
        return "ltx25-msr"
    if _SPECIAL_PURPOSE.search(lower):
        return None
    if "h3" in lower and "ref2va" in lower:
        return "h3"
    if "wan" not in lower:
        return None
    if "ti2v" in lower:
        return "wan22-ti2v"
    if re.search(r"wan[ _-]?2[._]?2", lower):
        if re.search(r"low[_-]?noise", lower):
            return None  # loaded with its high-noise partner
        if "i2v" in lower:
            return "wan22-i2v"
        if "t2v" in lower:
            return "wan22-t2v"
        return None
    return "wan21-i2v" if "i2v" in lower else "wan21-t2v"


_HIGH_NOISE = re.compile(r"(h)(igh)([_-]?)(n)(oise)", re.IGNORECASE)


def low_noise_partner(name: str) -> str:
    """The low-noise expert's file for a Wan 2.2 high-noise file: high_noise -> low_noise,
    HighNoise -> LowNoise (also in a folder name)."""
    return _HIGH_NOISE.sub(
        lambda m: ("L" if m.group(1).isupper() else "l") + ("ow" if m.group(2).islower() else "OW") + m.group(3)
        + m.group(4) + m.group(5),
        name,
    )


def speed_loras(family: ComfyVideoFamily, loras: Sequence[str]) -> tuple[str, ...] | None:
    """The speed LoRA(s) the family's fast mode needs, when ComfyUI has them. Wan 2.2 needs two."""
    lowered = [(name, name.lower()) for name in loras]

    def find(*parts: str) -> str | None:
        return next((name for name, low in lowered if all(p in low for p in parts)), None)

    if family == "h3":
        found = find("h3", "dmad", "4step")
        return (found,) if found else None
    if family == "wan22-i2v":
        high, low = find("wan2.2", "i2v", "lightx2v", "high_noise"), find("wan2.2", "i2v", "lightx2v", "low_noise")
        return (high, low) if high and low else None
    if family == "wan21-i2v":
        found = find("lightx2v", "i2v", "14b", "480p")
        return (found,) if found else None
    if family == "wan21-t2v":
        # lightx2v's Wan 2.1 T2V 14B step-distill LoRA; it also speeds up Wan 2.1 T2V finetunes.
        found = find("lightx2v", "t2v", "14b")
        return (found,) if found else None
    return None


def msr_lora(loras: Sequence[str]) -> str | None:
    """OSM: the Licon MSR LoRA for LTX 2.5, when ComfyUI has it."""
    return next((name for name in loras if "msr" in name.lower() and "ltx" in name.lower()), None)


def video_loras(names: Sequence[str]) -> list[str]:
    return sorted(
        (n for n in names if _VIDEO_LORA.search(n) and not _SPEED_LORA.search(n) and "animate" not in n.lower()),
        key=str.lower,
    )


def _label(name: str) -> str:
    stem = name.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"\.(safetensors|gguf|ckpt|pt|pth)$", "", stem, flags=re.IGNORECASE)


def catalog_models(lists: Mapping[ComfyVideoModelSource, Sequence[str]], *, msr_ready: bool = False) -> list[ComfyVideoModelEntry]:
    """`msr_ready`: ComfyUI has the MSR LoRA and nodes, so LTX 2.5 multi-subject reference can run."""
    entries: list[ComfyVideoModelEntry] = []
    for source, names in lists.items():
        present = set(names)
        for name in names:
            family = family_of(name)
            if family is None or (family == "ltx25-msr" and not msr_ready):
                continue
            if family in ("wan22-i2v", "wan22-t2v") and low_noise_partner(name) not in present:
                continue
            label = re.sub(r"[_-]?high[_-]?noise", "", _label(name), flags=re.IGNORECASE) + (
                " (GGUF)" if source == "unet_gguf" else ""
            )
            entries.append(
                ComfyVideoModelEntry(
                    name=name,
                    family=family,
                    source=source,
                    label=label,
                    minFreeRamGb=min_free_ram_gb(family, source, name),
                )
            )
    return sorted(entries, key=lambda e: (e.family, e.label.lower()))


def family_defaults(loras: Sequence[str]) -> list[ComfyVideoFamilyDefaults]:
    return [
        ComfyVideoFamilyDefaults(
            family=family,
            label=info.label,
            width=info.width,
            height=info.height,
            fps=info.fps,
            durationSeconds=info.seconds,
            maxSeconds=info.max_seconds,
            steps=info.steps,
            cfg=info.cfg,
            fastAvailable=speed_loras(family, loras) is not None,
            fastSteps=info.fast_steps,
            startFrame=info.start_frame,
            references=info.references,
            usesNegativePrompt=info.uses_negative,
            hasAudio=info.has_audio,
            maxReferences=info.max_references,
            backgroundSlot=info.background_slot,
            voiceSlots=info.voice_slots,
        )
        for family, info in FAMILIES.items()
    ]


def frame_count(family: ComfyVideoFamily, seconds: float) -> int:
    """Frames for a clip of about ``seconds``: 4k+1 for Wan, 5+17k for H3."""
    info = FAMILIES[family]
    seconds = min(max(seconds, 1.0), info.max_seconds)
    if family == "h3":
        return 5 + 17 * max(1, round((seconds * info.fps - 5) / 17))
    if family == "ltx25-msr":
        return 8 * max(1, round(seconds * info.fps / 8)) + 1
    return 4 * max(1, round(seconds * info.fps / 4)) + 1


def _snap(value: int, grid: int) -> int:
    return max(grid, (value // grid) * grid)


def h3_prompt(params: ComfyVideoParams, pictures: int, seconds: float) -> str:
    """H3 reads a structured prompt. A typed one (starting "subject_definitions:") goes as it is."""
    if params.prompt.lstrip().lower().startswith("subject_definitions:"):
        return params.prompt
    subjects = "\n".join(
        f"<Subject {i}> is the person, place or thing shown in <Picture {i}>." for i in range(1, pictures + 1)
    )
    sound = params.soundPrompt.strip() or "Natural sound that fits the scene."
    return (
        f"subject_definitions:\n{subjects}\n\n"
        f"summary:\n[reference generation] {params.prompt}\n\n"
        f"detailed_description:\n[Shot 1] 00:00.000-{seconds:05.2f}0. {params.prompt} "
        "No text, letters, logos or writing anywhere in the frame.\n\n"
        f"overall_soundscape:\n{sound}\n\n"
        "non_diegetic_music:\nN/A"
    )


def h3_with_voices(prompt: str, subjects: Sequence[int]) -> str:
    """OSM: tell H3 whose voice each reference audio is. ``subjects[i]`` is the subject number of <Audio i+1>.

    Each voice is declared in subject_definitions and marked "reference" in retention_analysis (follow the
    timbre, do not copy the recording or its words). A prompt that already names an <Audio N> is left alone."""
    if not subjects or "<Audio " in prompt:
        return prompt
    declare = "\n".join(
        f"<Audio {i}> is the voice-timbre reference for <Subject {n}> (S{n})." for i, n in enumerate(subjects, 1)
    )
    retain = "\n".join(
        f"<Audio {i}>: reference - <Subject {n}> follows <Audio {i}>'s voice timbre and delivery without copying the original signal."
        for i, n in enumerate(subjects, 1)
    )
    sections = re.split(r"(?m)^(?=[a-z_]+:\s*$)", prompt)
    out: list[str] = []
    retained = False
    for part in sections:
        head = part.split("\n", 1)[0].strip()
        if head == "subject_definitions:":
            part = part.rstrip("\n") + "\n" + declare + "\n\n"
        elif head == "retention_analysis:":
            part = part.rstrip("\n") + "\n" + retain + "\n\n"
            retained = True
        elif head == "detailed_description:" and not retained:
            out.append("retention_analysis:\n" + retain + "\n\n")
            retained = True
        out.append(part)
    return "".join(out)


@dataclass(frozen=True)
class VideoPlan:
    graph: Graph
    frames: int
    fps: int


def _load_model(b: GraphBuilder, name: str, source: ComfyVideoModelSource) -> list[object]:
    if source == "unet_gguf":
        return b.add("UnetLoaderGGUF", unet_name=name)
    return b.add("UNETLoader", unet_name=name, weight_dtype="default")


def _with_loras(b: GraphBuilder, model: list[object], names: Sequence[str], params: ComfyVideoParams) -> list[object]:
    for name in names:
        model = b.add("LoraLoaderModelOnly", model=model, lora_name=name, strength_model=1.0)
    for lora in params.loras:
        model = b.add("LoraLoaderModelOnly", model=model, lora_name=lora.name, strength_model=lora.strength)
    return model


def _save(b: GraphBuilder, images: list[object], fps: int, audio: list[object] | None = None) -> None:
    inputs: dict[str, object] = {
        "images": images,
        "frame_rate": fps,
        "loop_count": 0,
        "filename_prefix": OUTPUT_PREFIX,
        "format": "video/h264-mp4",
        "pix_fmt": "yuv420p",
        "crf": 19,
        "save_metadata": False,
        "trim_to_audio": False,
        "pingpong": False,
        "save_output": True,
    }
    if audio is not None:
        inputs["audio"] = audio
    b.add("VHS_VideoCombine", **inputs)


def _wan_text(b: GraphBuilder, params: ComfyVideoParams) -> tuple[list[object], list[object]]:
    clip = b.add("CLIPLoader", clip_name=WAN_TEXT_ENCODER, type="wan", device=WAN_ENCODER_DEVICE)
    positive = b.add("CLIPTextEncode", clip=clip, text=params.prompt)
    negative = b.add("CLIPTextEncode", clip=clip, text=params.negativePrompt.strip() or WAN_DEFAULT_NEGATIVE)
    return positive, negative


def plan_video(
    params: ComfyVideoParams,
    *,
    start_frame: str | None,
    references: Sequence[str],
    seed: int,
    loras: Sequence[str],
    background: str | None = None,
    voices: Mapping[int, str] | None = None,
) -> VideoPlan:
    """The ComfyUI workflow for one clip. Images are names ComfyUI's LoadImage takes; ``voices`` maps a
    subject number (1 = first reference) to an uploaded audio file name."""
    family = params.family
    info = FAMILIES[family]
    if background is not None and not info.background_slot:
        raise CapabilityFailedError(f"{info.label} has no background slot.", code=COMFYUI_FAILED)
    voices = dict(voices or {})
    if voices and not info.voice_slots:
        raise CapabilityFailedError(f"{info.label} takes no voices.", code=COMFYUI_FAILED)
    for subject in voices:
        if not 1 <= subject <= min(info.voice_slots, len(references)):
            raise CapabilityFailedError(
                f"{info.label} takes a voice only for subjects 1 to {info.voice_slots} that have a reference image.",
                code=COMFYUI_FAILED,
            )
    if info.start_frame == "required" and start_frame is None:
        raise CapabilityFailedError(f"{info.label} starts from an image: add a start frame.", code=COMFYUI_FAILED)
    if family == "h3" and not references:
        raise CapabilityFailedError("H3 needs at least one reference image.", code=COMFYUI_FAILED)
    speed = speed_loras(family, loras) if params.fast else None
    if family == "h3" and speed is None:
        raise CapabilityFailedError(
            "H3 runs with its 4-step DMAD LoRA, which ComfyUI does not have.", code=COMFYUI_UNAVAILABLE
        )
    steps = params.steps or (info.fast_steps if speed else info.steps)
    cfg = params.cfg if params.cfg is not None else (1.0 if speed else info.cfg)
    frames = frame_count(family, params.durationSeconds)
    b = GraphBuilder()

    if family == "ltx25-msr":
        return _ltx_msr(b, params, references, seed, loras, frames, background, voices)

    if family == "h3":
        width, height = _snap(params.width, 32), _snap(params.height, 32)
        pictures = [*references, *([start_frame] if start_frame else [])]
        model = _with_loras(b, _load_model(b, params.model, params.source), speed or (), params)
        model = b.add("MiniMaxH3SigmaShift", model=model, shift_video=12.0, shift_audio=2.0)
        clip = b.add("CLIPLoader", clip_name=H3_TEXT_ENCODER, type="minimax", device=H3_ENCODER_DEVICE)
        vae = b.add("VAELoader", vae_name=H3_VIDEO_VAE)
        audio_vae = b.add("VAELoader", vae_name=H3_AUDIO_VAE)
        refs = {f"ref_images.ref_image_{i}": b.add("LoadImage", image=name) for i, name in enumerate(pictures)}
        voice_subjects = sorted(voices)
        for i, subject in enumerate(voice_subjects):
            refs[f"ref_audios.ref_audio_{i}"] = b.add("LoadAudio", audio=voices[subject])
        cond = b.add(
            "MiniMaxH3ReferenceToVideo",
            prompt=h3_with_voices(h3_prompt(params, len(pictures), frames / info.fps), voice_subjects),
            width=width,
            height=height,
            length=frames,
            ref_image_size="match",
            clip=clip,
            vae=vae,
            audio_vae=audio_vae,
            **refs,
        )
        guider = b.add("BasicGuider", model=model, conditioning=cond)
        noise = b.add("RandomNoise", noise_seed=seed)
        sampler = b.add("KSamplerSelect", sampler_name="euler")
        sigmas = b.add("BasicScheduler", scheduler="simple", steps=steps, denoise=1.0, model=model)
        sampled = b.add(
            "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=output(cond, 1)
        )
        parts = b.add("LTXVSeparateAVLatent", av_latent=output(sampled, 1))
        video = b.add("VAEDecode", samples=parts, vae=vae)
        audio = b.add("VAEDecodeAudio", samples=output(parts, 1), vae=audio_vae)
        _save(b, video, info.fps, audio)
        return VideoPlan(b.graph, frames, info.fps)

    width, height = _snap(params.width, 16), _snap(params.height, 16)
    if family in ("wan22-i2v", "wan22-t2v"):
        # Two 14B experts: high noise for the first half of the steps, low noise for the rest.
        high = _with_loras(b, _load_model(b, params.model, params.source), speed[:1] if speed else (), params)
        low = _with_loras(
            b, _load_model(b, low_noise_partner(params.model), params.source), speed[1:] if speed else (), params
        )
        shift = 5.0 if speed else 8.0
        high = b.add("ModelSamplingSD3", model=high, shift=shift)
        low = b.add("ModelSamplingSD3", model=low, shift=shift)
        positive, negative = _wan_text(b, params)
        vae = b.add("VAELoader", vae_name=WAN21_VAE)
        if family == "wan22-i2v":
            assert start_frame is not None
            cond = b.add(
                "WanImageToVideo",
                positive=positive,
                negative=negative,
                vae=vae,
                width=width,
                height=height,
                length=frames,
                batch_size=1,
                start_image=b.add("LoadImage", image=start_frame),
            )
            positive, negative, latent = cond, output(cond, 1), output(cond, 2)
        else:
            latent = b.add("EmptyHunyuanLatentVideo", width=width, height=height, length=frames, batch_size=1)
        switch = max(1, steps // 2)
        common = {"noise_seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "euler", "scheduler": "simple"}
        first = b.add(
            "KSamplerAdvanced",
            model=high,
            add_noise="enable",
            positive=positive,
            negative=negative,
            latent_image=latent,
            start_at_step=0,
            end_at_step=switch,
            return_with_leftover_noise="enable",
            **common,
        )
        samples = b.add(
            "KSamplerAdvanced",
            model=low,
            add_noise="disable",
            positive=positive,
            negative=negative,
            latent_image=first,
            start_at_step=switch,
            end_at_step=10000,
            return_with_leftover_noise="disable",
            **common,
        )
        _save(b, b.add("VAEDecode", samples=samples, vae=vae), info.fps)
        return VideoPlan(b.graph, frames, info.fps)

    model = _with_loras(b, _load_model(b, params.model, params.source), speed or (), params)
    model = b.add("ModelSamplingSD3", model=model, shift=8.0)
    positive, negative = _wan_text(b, params)
    sampler_name = "uni_pc"
    if family == "wan22-ti2v":
        vae = b.add("VAELoader", vae_name=WAN22_VAE)
        extra: dict[str, object] = {}
        if start_frame is not None:
            extra["start_image"] = b.add("LoadImage", image=start_frame)
        latent = b.add(
            "Wan22ImageToVideoLatent", vae=vae, width=width, height=height, length=frames, batch_size=1, **extra
        )
    elif family == "wan21-i2v":
        assert start_frame is not None
        vae = b.add("VAELoader", vae_name=WAN21_VAE)
        image = b.add("LoadImage", image=start_frame)
        vision = b.add(
            "CLIPVisionEncode", clip_vision=b.add("CLIPVisionLoader", clip_name=WAN_CLIP_VISION), image=image, crop="none"
        )
        cond = b.add(
            "WanImageToVideo",
            positive=positive,
            negative=negative,
            vae=vae,
            width=width,
            height=height,
            length=frames,
            batch_size=1,
            clip_vision_output=vision,
            start_image=image,
        )
        positive, negative, latent = cond, output(cond, 1), output(cond, 2)
    else:
        vae = b.add("VAELoader", vae_name=WAN21_VAE)
        latent = b.add("EmptyHunyuanLatentVideo", width=width, height=height, length=frames, batch_size=1)
    if speed and family in ("wan21-i2v", "wan21-t2v"):
        sampler_name = "lcm"  # lightx2v's step-distill LoRAs are made for LCM sampling
    samples = b.add(
        "KSampler",
        model=model,
        seed=seed,
        steps=steps,
        cfg=cfg,
        sampler_name=sampler_name,
        scheduler="simple",
        positive=positive,
        negative=negative,
        latent_image=latent,
        denoise=1.0,
    )
    _save(b, b.add("VAEDecode", samples=samples, vae=vae), info.fps)
    return VideoPlan(b.graph, frames, info.fps)


def _ltx_msr(
    b: GraphBuilder, params: ComfyVideoParams, references: Sequence[str], seed: int, loras: Sequence[str], frames: int,
    background: str | None = None, voices: Mapping[int, str] | None = None,
) -> VideoPlan:
    """OSM: LTX 2.5 with the Licon MSR LoRA: each reference gets its own learned slot in the video latent.
    One pass of the MSR sample workflow's first stage, with picture and sound."""
    info = FAMILIES["ltx25-msr"]
    lora = msr_lora(loras)
    if lora is None:
        raise CapabilityFailedError("LTX multi-subject reference needs the Licon MSR LoRA, which ComfyUI does not have.",
                                    code=COMFYUI_UNAVAILABLE)
    if not references:
        raise CapabilityFailedError(f"{info.label} needs at least one reference image.", code=COMFYUI_FAILED)
    subject_slots = MSR_SLOTS[:-1] if background is not None else MSR_SLOTS
    if len(references) > len(subject_slots):
        raise CapabilityFailedError(
            f"{info.label} takes at most {len(subject_slots)} reference images"
            + (" besides the background." if background is not None else "."),
            code=COMFYUI_FAILED,
        )
    width, height = _snap(params.width, 32), _snap(params.height, 32)
    base = _with_loras(b, _load_model(b, params.model, params.source), (), params)
    msr = b.add(MSR_LORA_NODE, model=base, lora_name=lora, strength_model=1.0)
    clip = b.add("CLIPLoader", clip_name=LTX_TEXT_ENCODER, type="ltxv", device=LTX_ENCODER_DEVICE)
    video_vae = b.add("VAELoader", vae_name=LTX_VIDEO_VAE)
    audio_vae = b.add("VAELoader", vae_name=LTX_AUDIO_VAE)
    positive = b.add("CLIPTextEncode", clip=clip, text=params.prompt)
    negative = b.add("CLIPTextEncode", clip=clip, text=params.negativePrompt.strip() or LTX_DEFAULT_NEGATIVE)
    cond = b.add("LTXVConditioning", positive=positive, negative=negative, frame_rate=float(info.fps))
    empty = b.add("EmptyLTXVLatentVideo", width=width, height=height, length=frames, batch_size=1)
    pictures = {slot: b.add("LoadImage", image=name) for slot, name in zip(subject_slots, references)}
    if background is not None:
        pictures[MSR_SLOTS[-1]] = b.add("LoadImage", image=background)
    for subject, name in sorted((voices or {}).items()):
        sound = b.add("LoadAudio", audio=name)
        pictures[MSR_VOICE_SLOTS[subject - 1]] = b.add("LTXVAudioVAEEncode", audio=sound, audio_vae=audio_vae)
    guide = b.add(MSR_GUIDE_NODE, positive=cond, negative=output(cond, 1), vae=video_vae, latent=empty,
                  msr_parameters=output(msr, 1), strength=1.0, reference_frames="33", use_tiled_encode=False,
                  tile_size=256, tile_overlap=64, **pictures)
    audio = b.add("LTXVEmptyLatentAudio", frames_number=frames, frame_rate=info.fps, batch_size=1, audio_vae=audio_vae)
    av = b.add("LTXVConcatAVLatent", video_latent=output(guide, 2), audio_latent=audio)
    guider = b.add("CFGGuider", model=msr, positive=guide, negative=output(guide, 1), cfg=params.cfg if params.cfg is not None else info.cfg)
    samples = b.add("SamplerCustomAdvanced", noise=b.add("RandomNoise", noise_seed=seed), guider=guider,
                    sampler=b.add("KSamplerSelect", sampler_name="euler_ancestral"),
                    sigmas=b.add("ManualSigmas", sigmas=LTX_DISTILLED_SIGMAS), latent_image=av)
    parts = b.add("LTXVSeparateAVLatent", av_latent=samples)
    cropped = b.add("LTXVCropGuides", positive=guide, negative=output(guide, 1), latent=parts)
    video = b.add("VAEDecodeTiled", samples=output(cropped, 2), vae=video_vae, tile_size=512, overlap=64,
                  temporal_size=64, temporal_overlap=16)
    sound = b.add("LTXVAudioVAEDecode", samples=output(parts, 1), audio_vae=audio_vae)
    _save(b, video, info.fps, sound)
    return VideoPlan(b.graph, frames, info.fps)


class ComfyVideoExecutor:
    def __init__(
        self,
        assets: AssetResolver,
        client: Callable[[], ComfyUIClient | None],
        base_url: Callable[[], str],
        pick_seed: Callable[[int | None], int],
        free_ram_gb: Callable[[], float | None],
        free_gpu: Callable[[], None] = lambda: None,
        release_comfyui: Callable[[str], bool] = lambda when: False,
        on_failure: Callable[[str, str], None] = lambda generation_id, message: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._assets = assets
        self._client = client
        self._base_url = base_url
        self._pick_seed = pick_seed
        self._free_ram_gb = free_ram_gb
        self._free_gpu = free_gpu
        # Frees ComfyUI's models ("after_job" per Settings, "need_room" when RAM is short); True when
        # something was freed. Raises ComfyUIError.
        self._release_comfyui = release_comfyui
        self._on_failure = on_failure
        self._clock = clock
        # OSM: the (family, source, model) ComfyUI kept loaded after the last clip, and the free RAM then.
        self._kept: tuple[str, str, str] | None = None
        self._kept_free_gb: float | None = None

    def validate_params(self, spec: Mapping[str, object], *, contract_version: int) -> None:
        if contract_version != _SUPPORTED_CONTRACT_VERSION:
            raise ValueError(f"comfy-video does not support contract_version {contract_version}")
        _params_from_spec(spec)
        _inputs_from_spec(spec)

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        return (VIDEO_OUTPUT_PLAN,)

    def execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome | None:
        try:
            return self._execute(generation, outputs, session)
        except CapabilityFailedError as exc:
            self._on_failure(generation.id, exc.detail)
            raise

    def _image_path(self, asset_id: str, what: str) -> str:
        return self._asset_path(asset_id, "image", what)

    def _asset_path(self, asset_id: str, kind: Literal["image", "audio"], what: str) -> str:
        return require_existing_asset(
            self._assets, asset_id, media_kind=kind, unavailable=f"the {what} is no longer available"
        ).path

    def _execute(
        self,
        generation: GenerationRecord,
        outputs: tuple[OutputAllocation, ...],
        session: JobSession,
    ) -> ExecutionOutcome | None:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        params = _params_from_spec(generation.spec)
        inputs = _inputs_from_spec(generation.spec)
        if len(outputs) != 1 or outputs[0].plan.slot != "output":
            raise ValueError("comfy-video requires a single 'output' allocation")
        start_path = self._image_path(inputs.startFrame.assetId, "start frame") if inputs.startFrame else None
        reference_paths = [self._image_path(ref.assetId, "reference image") for ref in inputs.references]
        background_path = self._image_path(inputs.background.assetId, "background image") if inputs.background else None
        voice_paths = {voice.subject: self._asset_path(voice.assetId, "audio", "voice") for voice in inputs.voices}
        client = self._client()
        if client is None:
            raise CapabilityFailedError("ComfyUI videos are not available in this build.", code=COMFYUI_UNAVAILABLE)
        base_url = self._base_url()
        session.set_progress("preparing", 1)
        try:
            loras = client.list_models(base_url, "loras")
            start = client.upload_image(base_url, start_path) if start_path else None
            references = [client.upload_image(base_url, path) for path in reference_paths]
            background = client.upload_image(base_url, background_path) if background_path else None
            voices = {subject: client.upload_image(base_url, path) for subject, path in voice_paths.items()}
        except ComfyUIError as exc:
            raise CapabilityFailedError(str(exc), code=COMFYUI_UNAVAILABLE) from exc
        plan = plan_video(params, start_frame=start, references=references, seed=self._pick_seed(params.seed), loras=loras,
                          background=background, voices=voices)
        session.raise_if_cancelled()
        # ComfyUI shares the GPUs and RAM with OSM. OSM lets go of its model; when RAM is still short,
        # ComfyUI drops the models it holds from earlier jobs before the check.
        self._free_gpu()
        key = (params.family, params.source, params.model)
        free = self._free_ram_gb()
        need = min_free_ram_gb(params.family, params.source, params.model, params.durationSeconds)
        if self._reuses_kept_model(key, free) and free is not None and free >= RAM_FLOOR_GB + REUSE_MARGIN_GB:
            need = RAM_FLOOR_GB + REUSE_MARGIN_GB
            logger.info("ComfyUI still holds %s from the last clip: reusing it.", _label(params.model))
        if free is not None and free < need:
            session.set_progress("freeing_comfyui", 2)
            self._kept = None
            try:
                freed = self._release_comfyui("need_room")
            except ComfyUIError as exc:
                raise CapabilityFailedError(str(exc), code=COMFYUI_UNAVAILABLE) from exc
            if freed:
                free = self._wait_for_room(need, session)
        if free is not None and free < need:
            hint = (
                " A GGUF build of this model needs far less."
                if params.source != "unet_gguf"
                else " Close other programs, then try again."
            )
            raise CapabilityFailedError(
                f"{_label(params.model)} needs about {need:.0f} GB of free RAM to start, and {free:.0f} GB is free.{hint}",
                code=COMFYUI_LOW_MEMORY,
            )
        session.start_api()
        self._kept = None
        # From here the job holds the shared generation slot; it must end it, or the queue stalls.
        try:
            self._run(client, base_url, plan.graph, outputs[0].dest_path, generation.id, session)
            if FAMILIES[params.family].has_audio:
                session.set_progress("leveling_audio", 98)
                level_clip_audio(outputs[0].dest_path)
        except Exception as exc:
            self._release(session, None)
            session.fail(exc.detail if isinstance(exc, CapabilityFailedError) else str(exc))
            raise
        self._release(session, key)
        session.set_progress("complete", 100)
        session.complete(outputs[0].dest_path)
        return None

    def _reuses_kept_model(self, key: tuple[str, str, str], free: float | None) -> bool:
        """OSM: ComfyUI still holds this model from the last clip, and nothing has taken RAM since."""
        if self._kept != key or free is None or self._kept_free_gb is None:
            return False
        return free >= self._kept_free_gb - REUSE_DROP_GB

    def _wait_for_room(self, need: float, session: JobSession) -> float | None:
        """OSM: after ComfyUI frees its models, wait (a bounded time) for the RAM to come back."""
        free = self._free_ram_gb()
        for _ in range(ROOM_WAIT_TRIES):
            if free is None or free >= need:
                break
            if session.wait_cancelled(ROOM_WAIT_SECONDS):
                raise GenerationCancelledError()
            free = self._free_ram_gb()
        return free

    def _release(self, session: JobSession, key: tuple[str, str, str] | None) -> None:
        """Give the GPUs and RAM back as Settings say, before the job ends its slot so the next job
        does not reach ComfyUI mid-restart. A failed release does not fail a finished clip.
        ``key``: the model of a finished clip, remembered when ComfyUI keeps it loaded."""
        session.set_progress("freeing_comfyui", 98)
        try:
            kept = not self._release_comfyui("after_job")
        except ComfyUIError as exc:
            logger.warning("Could not free ComfyUI after a video job: %s", exc)
            kept = False
        if kept:
            logger.info("ComfyUI keeps the video model loaded (Settings: keep loaded).")
        self._kept = key if kept else None
        self._kept_free_gb = self._free_ram_gb() if self._kept else None

    def _run(
        self,
        client: ComfyUIClient,
        base_url: str,
        graph: Graph,
        dest_path: str,
        generation_id: str,
        session: JobSession,
    ) -> None:
        session.set_progress("queued", 3)
        try:
            prompt_id = client.submit(base_url, graph, client_id=f"osm-{uuid.uuid4().hex[:12]}")
        except ComfyUIError as exc:
            raise CapabilityFailedError(str(exc), code=COMFYUI_FAILED) from exc
        logger.info("Video Studio %s: ComfyUI prompt %s", generation_id, prompt_id)
        run = self._follow(client, base_url, prompt_id, session)
        if not run.videos:
            raise CapabilityFailedError("ComfyUI finished without a video.", code=COMFYUI_FAILED)
        session.set_progress("downloading", 97)
        try:
            client.download(base_url, run.videos[0], dest_path)
        except ComfyUIError as exc:
            raise CapabilityFailedError(str(exc), code=COMFYUI_FAILED) from exc

    def _follow(self, client: ComfyUIClient, base_url: str, prompt_id: str, session: JobSession) -> ComfyRun:
        """Wait for the prompt to end. Cancels it at ComfyUI when OSM cancels or RAM runs out."""
        last_answer = self._clock()
        checks = 0
        while True:
            if session.wait_cancelled(RAM_CHECK_SECONDS):
                client.cancel(base_url, prompt_id)
                raise GenerationCancelledError()
            free = self._free_ram_gb()
            if free is not None and free < RAM_FLOOR_GB:
                client.cancel(base_url, prompt_id)
                raise CapabilityFailedError(
                    f"Stopped the video: free RAM fell to {free:.0f} GB, and the PC would freeze. "
                    "Close other programs or use a GGUF model, then try again.",
                    code=COMFYUI_LOW_MEMORY,
                )
            checks += 1
            if checks % STATUS_EVERY:
                continue
            try:
                run = client.get_run(base_url, prompt_id)
                last_answer = self._clock()
            except ComfyUIError as exc:
                if self._clock() - last_answer >= UNANSWERED_LIMIT_SECONDS:
                    client.cancel(base_url, prompt_id)
                    raise CapabilityFailedError(
                        f"{exc} No answer for {UNANSWERED_LIMIT_SECONDS / 60:.0f} minutes.", code=COMFYUI_FAILED
                    ) from exc
                logger.info("ComfyUI prompt %s: status check failed, retrying (%s)", prompt_id, exc)
                continue
            if run.state == "succeeded":
                return run
            if run.state == "failed":
                raise CapabilityFailedError(run.error or "ComfyUI could not finish the video.", code=COMFYUI_FAILED)
            if run.state == "missing":
                raise CapabilityFailedError(
                    "ComfyUI no longer knows this video job (it may have restarted).", code=COMFYUI_FAILED
                )
            session.set_progress("queued" if run.state == "queued" else "inference", 4 if run.state == "queued" else 50)


def _params_from_spec(spec: Mapping[str, object]) -> ComfyVideoParams:
    return model_from_spec(spec, "params", ComfyVideoParams)


def _inputs_from_spec(spec: Mapping[str, object]) -> ComfyVideoInputs:
    return model_from_spec(spec, "inputs", ComfyVideoInputs)
