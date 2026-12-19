"""OSM: the assistant's ComfyUI video tools: MiniMax H3 and Wan, the models of the Videos page."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from pydantic_ai import ModelRetry, RunContext

from api_types import (
    COMFY_VIDEO_MAX_LORAS, ComfyVideoFamilyDefaults, ComfyVideoInputs, ComfyVideoModelEntry,
    ComfyVideoParams, ComfyVideoVoice, CreateComfyVideoRequest, ImageLoraChoice, InputAssetRef,
)
from _routes._errors import HTTPError
from handlers.assistant_image_tools import check_image_asset, check_loras, validated
from handlers.assistant_tools import AssistantDeps, AssistantGeneration, JobNumber, listed, submit_job, tools

InputRule = Literal["none", "optional", "required"]
_H3_SPEED = "H3 runs only with its 4-step DMAD LoRA, which ComfyUI does not have. Add it to ComfyUI's loras folder."


class AssistantComfyVideoModel(BaseModel):
    model: str = Field(description="Pass this to generate_comfyui_video.")
    label: str
    family: str
    family_label: str
    available: bool
    unavailable_reason: str | None = None
    width: int
    height: int
    fps: int
    duration_seconds: float
    max_seconds: float
    steps: int
    cfg: float
    # Fast runs the family's speed LoRA: fast_steps at cfg 1.
    fast_available: bool
    fast_steps: int
    start_frame: InputRule
    reference_images: InputRule
    # One image can go to its own background slot (background_asset_id).
    background_slot: bool
    # How many subjects (the first ones) can be given a voice (voices).
    voice_slots: int
    makes_sound: bool
    uses_negative_prompt: bool
    # Free system RAM a job with this model needs to start; compare with free_ram_gb.
    min_free_ram_gb: float


class AssistantComfyVideoCatalog(BaseModel):
    models: list[AssistantComfyVideoModel]
    loras: list[str]
    free_ram_gb: float | None
    # Why no models are listed. None when ComfyUI answered.
    comfyui_error: str | None


def _entry(model: ComfyVideoModelEntry, family: ComfyVideoFamilyDefaults) -> AssistantComfyVideoModel:
    blocked = family.family == "h3" and not family.fastAvailable
    return AssistantComfyVideoModel(
        model=model.name, label=model.label, family=model.family, family_label=family.label,
        available=not blocked, unavailable_reason=_H3_SPEED if blocked else None,
        width=family.width, height=family.height, fps=family.fps, duration_seconds=family.durationSeconds,
        max_seconds=family.maxSeconds, steps=family.steps, cfg=family.cfg, fast_available=family.fastAvailable,
        fast_steps=family.fastSteps, start_frame=family.startFrame, reference_images=family.references,
        background_slot=family.backgroundSlot, voice_slots=family.voiceSlots,
        makes_sound=family.hasAudio, uses_negative_prompt=family.usesNegativePrompt, min_free_ram_gb=model.minFreeRamGb,
    )


def _catalog(deps: AssistantDeps) -> tuple[AssistantComfyVideoCatalog, dict[str, tuple[ComfyVideoModelEntry, ComfyVideoFamilyDefaults]]]:
    studio = deps.video_catalog()
    families = {family.family: family for family in studio.families}
    models = {model.name: (model, families[model.family]) for model in studio.models}
    listing = AssistantComfyVideoCatalog(
        models=[_entry(model, family) for model, family in models.values()],
        loras=studio.loras, free_ram_gb=studio.freeRamGb, comfyui_error=studio.comfyuiError,
    )
    return listing, models


@tools.tool
def list_comfyui_video_models(ctx: RunContext[AssistantDeps]) -> AssistantComfyVideoCatalog:
    """List the user's ComfyUI video models (MiniMax H3, Wan 2.2, Wan 2.1) for generate_comfyui_video.

    Each gives its defaults, longest clip, whether it needs a start frame or reference images, whether it
    makes sound, and the free RAM it needs to start. These are not in list_video_models (OSM's own LTX).
    """
    return _catalog(ctx.deps)[0]


class AssistantComfyVideoVoice(BaseModel):
    subject: int = Field(ge=1, le=5, description="1 for the first reference image, 2 for the second (the background does not count).")
    audio_asset_id: str = Field(min_length=1, description="An audio asset with about 5 seconds of that person speaking.")


class AssistantComfyVideoParams(BaseModel):
    model: str = Field(description="A model from list_comfyui_video_models.")
    prompt: str = Field(min_length=1, max_length=8000)
    negative_prompt: str = Field(default="", description="Only for models with uses_negative_prompt (Wan).")
    sound: str = Field(default="", description="What should be heard. Only for models that make sound (H3).")
    duration_seconds: float | None = Field(default=None, description="Omit for the model's default.")
    width: int | None = Field(default=None, description="Omit for the model's default.")
    height: int | None = Field(default=None, description="Omit for the model's default.")
    steps: int | None = Field(default=None, description="Omit for the model's default.")
    cfg: float | None = Field(default=None, description="Omit for the model's default.")
    seed: int | None = None
    fast: bool = Field(default=True, description="Use the family's speed LoRA when ComfyUI has it.")
    loras: list[ImageLoraChoice] = Field(default_factory=lambda: list[ImageLoraChoice](),
                                         description="Names from the list's loras, with strengths.")


def _check_audio_asset(deps: AssistantDeps, asset_id: str) -> None:
    try:
        asset = deps.assets.get_asset(asset_id)
    except HTTPError as exc:
        if exc.status_code != 404:
            raise
        raise ModelRetry(f"Audio {asset_id} was deleted. Tell the user and ask for another voice clip.") from exc
    kind = asset.metadata.mediaType
    if kind != "audio":
        raise ModelRetry(f"Asset {asset_id} is {'an' if kind == 'image' else 'a'} {kind}: a voice must be an audio asset.")


@tools.tool(retries=4)
def generate_comfyui_video(
    ctx: RunContext[AssistantDeps], params: AssistantComfyVideoParams, job_number: JobNumber,
    start_frame_asset_id: str | None = None, reference_asset_ids: list[str] | None = None,
    background_asset_id: str | None = None, voices: list[AssistantComfyVideoVoice] | None = None,
) -> AssistantGeneration:
    """Queue a clip on a ComfyUI video model and return its job ID.

    MiniMax H3 keeps the look of 1 to 3 reference images (image asset IDs) and makes sound with the
    picture; describe what is heard in sound. Wan image-to-video needs start_frame_asset_id; Wan
    text-to-video takes text only. LTX multi-subject reference takes up to 5 references; with
    background_asset_id (the place) it takes up to 4 subjects plus that background. voices keeps a
    subject's voice from a short audio asset: subjects 1 to 3 on H3, 1 or 2 on LTX multi-subject
    reference. Settings left out use the model's defaults.
    """
    deps, refs = ctx.deps, reference_asset_ids or []
    listing, models = _catalog(deps)
    if params.model not in models:
        names = listed(entry.model for entry in listing.models) or "none"
        hint = f" ComfyUI's models are not listed: {listing.comfyui_error}" if listing.comfyui_error else ""
        raise ModelRetry(f"{params.model} is not an installed ComfyUI video model. Installed: {names}.{hint}")
    model, family = models[params.model]
    entry = _entry(model, family)
    if not entry.available:
        raise ModelRetry(f"{entry.unavailable_reason} Tell the user.")
    label = family.label
    if family.family == "h3" and not params.fast:
        raise ModelRetry("MiniMax H3 always runs with its speed LoRA: leave fast on.")
    seconds = params.duration_seconds or family.durationSeconds
    if seconds > family.maxSeconds:
        raise ModelRetry(f"{label} makes clips of at most {family.maxSeconds:g} seconds. Ask the user, or use {family.maxSeconds:g}.")
    if params.sound and not family.hasAudio:
        raise ModelRetry(f"{label} makes no sound. Leave sound out, or use MiniMax H3 for a clip with sound.")
    if params.negative_prompt and not family.usesNegativePrompt:
        raise ModelRetry(f"{label} takes no negative prompt. Leave negative_prompt out and describe the scene instead.")
    if family.startFrame == "required" and start_frame_asset_id is None:
        raise ModelRetry(f"{label} starts from an image: pass start_frame_asset_id, or use a text-to-video model.")
    if family.startFrame == "none" and start_frame_asset_id is not None:
        raise ModelRetry(f"{label} makes video from text only: leave the start frame out, or use an image-to-video model.")
    if family.references == "required" and not refs:
        raise ModelRetry(f"{label} needs at least one reference image of who or what to show. Ask the user for one.")
    if family.references == "none" and refs:
        raise ModelRetry(f"{label} takes no reference images. Use MiniMax H3 to keep a person's look, or leave them out.")
    if background_asset_id is not None and not family.backgroundSlot:
        raise ModelRetry(f"{label} has no background slot: leave background_asset_id out and pass the place as a reference image.")
    most = family.maxReferences - (1 if background_asset_id is not None else 0)
    if len(refs) > most:
        extra = " besides the background" if background_asset_id is not None else ""
        raise ModelRetry(f"At most {most} reference images{extra} for {label}. Ask the user which to use.")
    voices = voices or []
    if voices and not family.voiceSlots:
        raise ModelRetry(f"{label} takes no voices: leave voices out.")
    for voice in voices:
        if voice.subject > family.voiceSlots or voice.subject > len(refs):
            raise ModelRetry(f"A voice can go only to subjects 1 to {min(family.voiceSlots, len(refs))} (the first reference images).")
    if len({voice.subject for voice in voices}) != len(voices):
        raise ModelRetry("Give each subject at most one voice.")
    for voice in voices:
        _check_audio_asset(deps, voice.audio_asset_id)
    for asset_id in ([start_frame_asset_id] if start_frame_asset_id else []) + refs + ([background_asset_id] if background_asset_id else []):
        check_image_asset(deps, asset_id)
    check_loras(params.loras, listing.loras, COMFY_VIDEO_MAX_LORAS)
    video_params = validated(ComfyVideoParams, {
        "prompt": params.prompt, "negativePrompt": params.negative_prompt, "soundPrompt": params.sound,
        "model": model.name, "family": model.family, "source": model.source, "loras": params.loras,
        "fast": params.fast, "width": params.width or family.width, "height": params.height or family.height,
        "durationSeconds": float(seconds), "steps": params.steps, "cfg": params.cfg, "seed": params.seed,
    })
    inputs = ComfyVideoInputs(
        startFrame=None if start_frame_asset_id is None else InputAssetRef(assetId=start_frame_asset_id),
        references=[InputAssetRef(assetId=asset_id) for asset_id in refs],
        background=None if background_asset_id is None else InputAssetRef(assetId=background_asset_id),
        voices=[ComfyVideoVoice(subject=voice.subject, assetId=voice.audio_asset_id) for voice in voices],
    )
    return submit_job(deps, job_number, deps.generations.create_comfy_video, CreateComfyVideoRequest(params=video_params, inputs=inputs))
