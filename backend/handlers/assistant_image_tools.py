"""OSM: the assistant's image tools. OSM's own Z-Image Turbo and the ComfyUI image models of the Images page."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, ValidationError
from pydantic_ai import ModelRetry, RunContext

from _routes._errors import HTTPError
from api_types import (
    COMFY_IMAGE_MAX_LORAS, COMFY_IMAGE_MAX_REFERENCES, ComfyImageFamilyDefaults, ComfyImageInputs, ComfyImageModelEntry,
    ComfyImageParams, CreateComfyImageRequest, CreateTextToImageRequest, Generation, ImageLoraChoice,
    InputAssetRef, TextToImageParams,
)
from handlers.assistant_tools import (
    AssistantDeps, AssistantGeneration, JobNumber, listed, prompt_provenance, submit_job, tools,
)
from handlers.queued_generation_handler import AnalyticsClient, AnalyticsRequestedBy
from services.features.image.text_to_image import refusal_message

OSM_Z_IMAGE = "osm-z-image-turbo"
OSM_Z_IMAGE_MAX_LORAS = 4
_OSM_Z_IMAGE_SIZE = 1024
ReferenceRule = Literal["none", "optional", "required"]


class AssistantImageModel(BaseModel):
    model: str = Field(description="Pass this to generate_image.")
    label: str
    engine: Literal["osm", "comfyui"]
    family: str
    available: bool
    unavailable_reason: str | None = None
    width: int
    height: int
    # None: OSM's Z-Image runs fixed steps and takes no cfg.
    steps: int | None
    cfg: float | None
    uses_negative_prompt: bool
    reference_images: ReferenceRule
    lora_list: Literal["osm_loras", "comfyui_loras"] | None
    max_loras: int
    text_encoders: list[str]
    default_text_encoder: str | None
    # OSM: fast mode (a speed LoRA) is installed for this model: fast_steps at cfg 1.
    fast_available: bool = False
    fast_steps: int | None = None


class AssistantImageCatalog(BaseModel):
    models: list[AssistantImageModel]
    osm_loras: list[str]
    comfyui_loras: list[str]
    # Why no ComfyUI models are listed. None when ComfyUI answered.
    comfyui_error: str | None


def _osm_entry(deps: AssistantDeps) -> AssistantImageModel:
    status = deps.image_status()
    provider = status.defaultProvider
    blocker = status.localBlocker if provider == "local" else status.falBlocker
    return AssistantImageModel(
        model=OSM_Z_IMAGE, label="Z-Image Turbo (OSM)" + (" via fal" if provider == "fal" else ""), engine="osm",
        family="z-image", available=blocker is None, unavailable_reason=None if blocker is None else refusal_message(blocker),
        width=_OSM_Z_IMAGE_SIZE, height=_OSM_Z_IMAGE_SIZE, steps=None, cfg=None, uses_negative_prompt=False,
        reference_images="none",
        # fal runs no LoRAs.
        lora_list="osm_loras" if provider == "local" else None, max_loras=OSM_Z_IMAGE_MAX_LORAS if provider == "local" else 0,
        text_encoders=[], default_text_encoder=None,
    )


def _comfy_entry(model: ComfyImageModelEntry, family: ComfyImageFamilyDefaults) -> AssistantImageModel:
    return AssistantImageModel(
        model=model.name, label=f"{model.label} ({family.label})", engine="comfyui", family=model.family, available=True,
        width=family.width, height=family.height, steps=family.steps, cfg=family.cfg,
        uses_negative_prompt=family.usesNegativePrompt, reference_images=family.referenceImages,
        lora_list="comfyui_loras", max_loras=COMFY_IMAGE_MAX_LORAS,
        text_encoders=family.textEncoders, default_text_encoder=family.textEncoder,
        fast_available=family.fastAvailable, fast_steps=family.fastSteps,
    )


def _catalog(deps: AssistantDeps) -> tuple[AssistantImageCatalog, dict[str, tuple[ComfyImageModelEntry, ComfyImageFamilyDefaults]]]:
    studio = deps.image_catalog()
    families = {family.family: family for family in studio.families}
    comfy = {model.name: (model, families[model.family]) for model in studio.models}
    listing = AssistantImageCatalog(
        models=[_osm_entry(deps), *(_comfy_entry(model, family) for model, family in comfy.values())],
        osm_loras=studio.zImageLoras, comfyui_loras=studio.comfyLoras, comfyui_error=studio.comfyuiError,
    )
    return listing, comfy


@tools.tool
def list_image_models(ctx: RunContext[AssistantDeps]) -> AssistantImageCatalog:
    """List the image models generate_image can use: OSM's own Z-Image Turbo and the user's ComfyUI image models.

    Each model gives its starting settings, which LoRA list it takes LoRAs from, its text encoders, and whether
    reference images are not used, optional (identity and look, FLUX.2 Klein) or required (the image to edit).
    """
    return _catalog(ctx.deps)[0]


class AssistantImageParams(BaseModel):
    model: str = Field(description="A model from list_image_models.")
    prompt: str = Field(min_length=1, max_length=4000)
    negative_prompt: str = Field(default="", description="Only for models with uses_negative_prompt.")
    width: int | None = Field(default=None, description="Omit for the model's default.")
    height: int | None = Field(default=None, description="Omit for the model's default.")
    steps: int | None = Field(default=None, description="ComfyUI models only. Omit for the model's default.")
    cfg: float | None = Field(default=None, description="ComfyUI models only. Omit for the model's default.")
    seed: int | None = None
    loras: list[ImageLoraChoice] = Field(default_factory=lambda: list[ImageLoraChoice](),
                                         description="Names from the model's lora_list, with strengths.")
    text_encoder: str | None = Field(default=None, description="One of the model's text_encoders. Omit for its default.")
    fast: bool = Field(default=True, description="Use fast mode where the model has fast_available (steps and cfg then follow it). "
                       "Set false only when the user asks for the slower full-step render.")


def check_loras(loras: list[ImageLoraChoice], available: list[str], limit: int) -> None:
    if len(loras) > limit:
        raise ModelRetry(f"At most {limit} LoRAs for this model. Ask the user which to keep.")
    for lora in loras:
        if lora.name not in available:
            offered = listed(available) if available else "none"
            raise ModelRetry(f"LoRA {lora.name} is not available for this model. Its LoRAs: {offered}.")


def check_image_asset(deps: AssistantDeps, asset_id: str) -> None:
    """Refuse an input that is not an image asset, or one that was deleted, with a message the model can act on."""
    try:
        asset = deps.assets.get_asset(asset_id)
    except HTTPError as exc:
        if exc.status_code != 404:
            raise
        raise ModelRetry(f"Image {asset_id} was deleted. Tell the user and ask for another image.") from exc
    kind = asset.metadata.mediaType
    if kind != "image":
        raise ModelRetry(f"Asset {asset_id} is {'an' if kind == 'audio' else 'a'} {kind}: it must be an image asset.")


def _check_references(deps: AssistantDeps, asset_ids: list[str], rule: ReferenceRule, label: str) -> list[InputAssetRef]:
    if rule == "none" and asset_ids:
        raise ModelRetry(f"{label} takes no reference images. Use FLUX.2 Klein, FLUX 3 Klein or Qwen Image 2.1 for references, "
                         "or Qwen Image Edit to edit an image, or leave the references out.")
    if rule == "required" and not asset_ids:
        raise ModelRetry(f"{label} edits an image: it needs the image to edit in reference_asset_ids. Ask the user for it.")
    if len(asset_ids) > COMFY_IMAGE_MAX_REFERENCES:
        raise ModelRetry(f"At most {COMFY_IMAGE_MAX_REFERENCES} reference images. Ask the user which to use.")
    for asset_id in asset_ids:
        check_image_asset(deps, asset_id)
    return [InputAssetRef(assetId=asset_id) for asset_id in asset_ids]


def validated[T: BaseModel](model: type[T], data: dict[str, object]) -> T:
    try:
        return model.model_validate(data)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}" for error in exc.errors())
        raise ModelRetry(f"Invalid image settings: {problems}.") from exc


@tools.tool(retries=4)
def generate_image(
    ctx: RunContext[AssistantDeps], params: AssistantImageParams, job_number: JobNumber,
    reference_asset_ids: list[str] | None = None,
) -> AssistantGeneration:
    """Queue one still image and return its job ID.

    Pick the model from list_image_models. Settings left out use that model's defaults.
    reference_asset_ids are image asset IDs: optional for FLUX.2 Klein (keeps a person's or object's look),
    required for Qwen Image Edit (the image to edit), refused by the rest. A finished image can start a video
    with image_to_video or join an Ingredients sheet.
    """
    deps, refs = ctx.deps, reference_asset_ids or []
    listing, comfy = _catalog(deps)
    if params.model == OSM_Z_IMAGE:
        entry = listing.models[0]
        _check_references(deps, refs, "none", entry.label)
        if params.text_encoder is not None:
            raise ModelRetry(f"{entry.label} takes no text encoder choice. Leave text_encoder out.")
        check_loras(params.loras, listing.osm_loras if entry.lora_list else [], OSM_Z_IMAGE_MAX_LORAS)
        request = CreateTextToImageRequest(params=validated(TextToImageParams, {
            "prompt": params.prompt, "promptProvenance": prompt_provenance(deps),
            "width": params.width or entry.width, "height": params.height or entry.height,
            "seed": params.seed, "loras": params.loras,
        }))
        generations = deps.generations

        def create_text_to_image(
            request: CreateTextToImageRequest, /, *, generation_id: str,
            analytics_client: AnalyticsClient, analytics_requested_by: AnalyticsRequestedBy,
        ) -> Generation:
            del analytics_requested_by  # Text-to-image records no requester.
            return generations.create_text_to_image(request, generation_id=generation_id, analytics_client=analytics_client)

        return submit_job(deps, job_number, create_text_to_image, request)
    if params.model not in comfy:
        names = listed(entry.model for entry in listing.models)
        hint = f" ComfyUI's models are not listed: {listing.comfyui_error}" if listing.comfyui_error else ""
        raise ModelRetry(f"{params.model} is not an installed image model. Installed: {names}.{hint}")
    model, family = comfy[params.model]
    label = f"{model.label} ({family.label})"
    references = _check_references(deps, refs, family.referenceImages, label)
    check_loras(params.loras, listing.comfyui_loras, COMFY_IMAGE_MAX_LORAS)
    if params.text_encoder is not None and params.text_encoder not in family.textEncoders:
        offered = listed(family.textEncoders) if family.textEncoders else "none (this model has its own)"
        raise ModelRetry(f"Text encoder {params.text_encoder} is not available for {label}. Its encoders: {offered}.")
    comfy_params = validated(ComfyImageParams, {
        "prompt": params.prompt, "negativePrompt": params.negative_prompt, "model": model.name,
        "family": model.family, "source": model.source, "textEncoder": params.text_encoder, "loras": params.loras,
        "width": params.width or family.width, "height": params.height or family.height,
        "steps": params.steps or family.steps, "cfg": family.cfg if params.cfg is None else params.cfg,
        "seed": params.seed, "fast": params.fast,
    })
    request = CreateComfyImageRequest(params=comfy_params, inputs=ComfyImageInputs(references=references))
    return submit_job(deps, job_number, deps.generations.create_comfy_image, request)
