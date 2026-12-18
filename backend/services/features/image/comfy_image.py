"""Image Studio: image models that run on the user's ComfyUI.

OSM: OSM itself loads only Z-Image Turbo. Every other image model on the user's PC (FLUX.2
Klein, SD 1.5 and SDXL checkpoints, Qwen Image Edit) lives in ComfyUI's model folders.
The Images page lists what ComfyUI has, and this executor builds the matching workflow,
queues it on ComfyUI, follows it and downloads the image into the output slot. The job holds
the local lane, so it never runs while OSM renders a video on the same cards.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from api_types import (
    ComfyImageFamily,
    ComfyImageFamilyDefaults,
    ComfyImageInputs,
    ComfyImageModelEntry,
    ComfyImageModelSource,
    ComfyImageParams,
)
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError
from services.comfyui.comfyui_client import ComfyRun, ComfyUIClient, ComfyUIError
from services.comfyui.graph import Graph, GraphBuilder as _Builder, output as _out
from services.features.image.text_to_image import IMAGE_OUTPUT_PLAN
from services.features.video.image_to_video import AssetResolver
from services.features.video.job_common import model_from_spec, require_existing_asset
from services.generation_queue.sessions import JobSession
from services.generation_queue.types import ExecutionOutcome, OutputAllocation, OutputPlan
from services.records import GenerationRecord

logger = logging.getLogger(__name__)

FEATURE = "comfy-image"
COMFYUI_UNAVAILABLE = "COMFYUI_UNAVAILABLE"
COMFYUI_FAILED = "COMFYUI_FAILED"
_SUPPORTED_CONTRACT_VERSION = 1
POLL_SECONDS = 1.0
# ComfyUI loads a model the first time it is used (minutes from a slow disk) and answers late
# meanwhile. Only this long without any answer fails the job.
UNANSWERED_LIMIT_SECONDS = 600.0
OUTPUT_PREFIX = "OSM/image"

KLEIN_TEXT_ENCODER = "qwen_3_4b.safetensors"
KLEIN_VAE = "flux2-vae.safetensors"
QWEN_TEXT_ENCODER = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
ZIMAGE_TEXT_ENCODER = "qwen_3_4b.safetensors"
# OSM's own Z-Image Turbo VAE (the Flux.1 autoencoder, diffusers layout), copied into ComfyUI's vae folder.
ZIMAGE_VAE = "z_image_turbo_vae.safetensors"
QWEN_VAE = "qwen_image_vae.safetensors"
# OSM: FLUX 3 Klein reads Qwen3-VL 4B (ComfyUI type "flux3") and decodes with the FLUX.2 VAE.
FLUX3_TEXT_ENCODER = "qwen3vl_4b_fp8_scaled.safetensors"
# OSM: Qwen Image 2.1 reads Qwen3-VL 8B (ComfyUI type "qwen_image") and has its own VAE.
QWEN21_TEXT_ENCODER = "qwen3vl_8b_int8_convrot.safetensors"
QWEN21_VAE = "qwen_image_2.1_vae_bf16.safetensors"

# Model files in ComfyUI's folders that are not image models: video, audio and segmentation.
_NOT_IMAGE = re.compile(
    r"wan|ltx|minimax|h3|hunyuan|infinite|acestep|ace_|sam\d|sam_|animate|vace|s2v|i2v|t2v|ti2v|video",
    re.IGNORECASE,
)
# OSM: speed LoRAs (chatrlabs Qwen Image 2.1 Turbo): fast mode applies them, so they are not offered as styles.
_SPEED_LORA = re.compile(r"omni[-_]turbo|turbo[-_]\d+step", re.IGNORECASE)
# OSM: the family's speed LoRA, matched by name, and the steps it is made for.
FAST_LORAS: Mapping[ComfyImageFamily, tuple[str, int]] = {"qwen-image-21": ("omni-turbo-8step", 8)}
# LoRAs named for a video model. The rest are offered for any image model.
_VIDEO_LORA = re.compile(r"wan|ltx|minimax|h3|lightx2v|solarrenderer|pika|animate|i2v|t2v|hunyuan", re.IGNORECASE)


@dataclass(frozen=True)
class _FamilyInfo:
    label: str
    width: int
    height: int
    steps: int
    cfg: float
    uses_negative: bool
    references: str  # "none" | "optional" | "required"
    default_encoder: str | None


FAMILIES: Mapping[ComfyImageFamily, _FamilyInfo] = {
    "flux2-klein": _FamilyInfo("FLUX.2 Klein", 768, 1344, 4, 1.0, False, "optional", KLEIN_TEXT_ENCODER),
    # Z-Image Turbo files run on ComfyUI (GGUF and finetunes). OSM's own copy stays native.
    "z-image": _FamilyInfo("Z-Image Turbo (ComfyUI)", 1024, 1024, 8, 1.0, False, "none", ZIMAGE_TEXT_ENCODER),
    "sd15": _FamilyInfo("Stable Diffusion 1.5", 512, 768, 25, 7.0, True, "none", None),
    "sdxl": _FamilyInfo("SDXL", 832, 1216, 30, 6.0, True, "none", None),
    "qwen-image-edit": _FamilyInfo("Qwen Image Edit", 1024, 1024, 20, 4.0, True, "required", QWEN_TEXT_ENCODER),
    # OSM: distilled like FLUX.2 Klein; 16 steps is ComfyUI's template.
    "flux3-klein": _FamilyInfo("FLUX 3 Klein", 832, 1216, 16, 1.0, False, "optional", FLUX3_TEXT_ENCODER),
    # OSM: one model for new images and edits; 35 steps at cfg 5 is the chatrlabs card's setting.
    "qwen-image-21": _FamilyInfo("Qwen Image 2.1", 1024, 1024, 35, 5.0, True, "optional", QWEN21_TEXT_ENCODER),
}


def family_of(name: str, source: ComfyImageModelSource) -> ComfyImageFamily | None:
    """The image family a ComfyUI model file belongs to, from its name. None: not an image model OSM runs."""
    lower = name.lower()
    if _NOT_IMAGE.search(lower):
        return None
    if source == "checkpoints":
        return "sdxl" if re.search(r"xl|pony|illustrious", lower) else "sd15"
    if re.search(r"flux[-_ ]?3", lower):
        return "flux3-klein"
    if re.search(r"qwen[-_ ]?image[-_ ]?2[._]?1", lower):
        return "qwen-image-21"
    if "klein" in lower or "flux-2" in lower or "flux2" in lower:
        return "flux2-klein"
    if re.search(r"z[-_ ]?image", lower):
        return "z-image"
    if "qwen" in lower and "edit" in lower:
        return "qwen-image-edit"
    return None


def _label(name: str) -> str:
    stem = name.replace("\\", "/").rsplit("/", 1)[-1]
    return re.sub(r"\.(safetensors|gguf|ckpt|pt|pth)$", "", stem, flags=re.IGNORECASE)


def catalog_models(lists: Mapping[ComfyImageModelSource, Sequence[str]]) -> list[ComfyImageModelEntry]:
    entries: list[ComfyImageModelEntry] = []
    for source, names in lists.items():
        for name in names:
            family = family_of(name, source)
            if family is not None:
                suffix = " (GGUF)" if source == "unet_gguf" else ""
                entries.append(ComfyImageModelEntry(name=name, family=family, source=source, label=_label(name) + suffix))
    return sorted(entries, key=lambda e: (e.family, e.label.lower()))


def image_loras(names: Sequence[str]) -> list[str]:
    return sorted((n for n in names if not _VIDEO_LORA.search(n) and not _SPEED_LORA.search(n)), key=str.lower)


def speed_lora(family: ComfyImageFamily, loras: Sequence[str]) -> str | None:
    """OSM: the family's speed LoRA when ComfyUI has it."""
    fast = FAST_LORAS.get(family)
    return None if fast is None else next((name for name in loras if fast[0] in name.lower()), None)


def family_defaults(text_encoders: Sequence[str], loras: Sequence[str] = ()) -> list[ComfyImageFamilyDefaults]:
    """Each family's starting settings and the text encoders ComfyUI has for it."""
    encoders = sorted(set(text_encoders), key=str.lower)
    out: list[ComfyImageFamilyDefaults] = []
    for family, info in FAMILIES.items():
        out.append(
            ComfyImageFamilyDefaults(
                family=family,
                label=info.label,
                width=info.width,
                height=info.height,
                steps=info.steps,
                cfg=info.cfg,
                textEncoder=info.default_encoder,
                textEncoders=encoders if info.default_encoder is not None else [],
                usesNegativePrompt=info.uses_negative,
                referenceImages=info.references,  # pyright: ignore[reportArgumentType]
                fastAvailable=speed_lora(family, loras) is not None,
                fastSteps=FAST_LORAS[family][1] if family in FAST_LORAS else None,
            )
        )
    return out




def _load_unet(b: _Builder, params: ComfyImageParams) -> list[object]:
    if params.source == "unet_gguf":
        return b.add("UnetLoaderGGUF", unet_name=params.model)
    return b.add("UNETLoader", unet_name=params.model, weight_dtype="default")


def _load_encoder(b: _Builder, name: str, clip_type: str) -> list[object]:
    if name.lower().endswith(".gguf"):
        return b.add("CLIPLoaderGGUF", clip_name=name, type=clip_type)
    return b.add("CLIPLoader", clip_name=name, type=clip_type, device="default")


def _model_loras(b: _Builder, model: list[object], params: ComfyImageParams) -> list[object]:
    for lora in params.loras:
        model = b.add("LoraLoaderModelOnly", model=model, lora_name=lora.name, strength_model=lora.strength)
    return model


def _klein(b: _Builder, params: ComfyImageParams, references: Sequence[str], seed: int) -> list[object]:
    model = _model_loras(b, _load_unet(b, params), params)
    clip = _load_encoder(b, params.textEncoder or KLEIN_TEXT_ENCODER, "flux2")
    vae = b.add("VAELoader", vae_name=KLEIN_VAE)
    positive = b.add("CLIPTextEncode", clip=clip, text=params.prompt)
    # Klein is distilled to run without guidance. Above cfg 1 the negative prompt counts.
    if params.cfg > 1.0:
        negative = b.add("CLIPTextEncode", clip=clip, text=params.negativePrompt)
    else:
        negative = b.add("ConditioningZeroOut", conditioning=positive)
    for name in references:
        image = b.add("LoadImage", image=name)
        scaled = b.add("ImageScaleToTotalPixels", image=image, upscale_method="lanczos", megapixels=1.0, resolution_steps=16)
        latent = b.add("VAEEncode", pixels=scaled, vae=vae)
        positive = b.add("ReferenceLatent", conditioning=positive, latent=latent)
        negative = b.add("ReferenceLatent", conditioning=negative, latent=latent)
    empty = b.add("EmptyFlux2LatentImage", width=params.width, height=params.height, batch_size=1)
    noise = b.add("RandomNoise", noise_seed=seed)
    sampler = b.add("KSamplerSelect", sampler_name="euler")
    sigmas = b.add("Flux2Scheduler", steps=params.steps, width=params.width, height=params.height)
    guider = b.add("CFGGuider", model=model, positive=positive, negative=negative, cfg=params.cfg)
    samples = b.add(
        "SamplerCustomAdvanced", noise=noise, guider=guider, sampler=sampler, sigmas=sigmas, latent_image=empty
    )
    return b.add("VAEDecode", samples=samples, vae=vae)


def _z_image(b: _Builder, params: ComfyImageParams, seed: int) -> list[object]:
    model = _model_loras(b, _load_unet(b, params), params)
    model = b.add("ModelSamplingAuraFlow", model=model, shift=3.0)
    clip = _load_encoder(b, params.textEncoder or ZIMAGE_TEXT_ENCODER, "lumina2")
    vae = b.add("VAELoader", vae_name=ZIMAGE_VAE)
    positive = b.add("CLIPTextEncode", clip=clip, text=params.prompt)
    # Turbo is distilled to run without guidance. Above cfg 1 the negative prompt counts.
    if params.cfg > 1.0:
        negative = b.add("CLIPTextEncode", clip=clip, text=params.negativePrompt)
    else:
        negative = b.add("ConditioningZeroOut", conditioning=positive)
    empty = b.add("EmptySD3LatentImage", width=params.width, height=params.height, batch_size=1)
    samples = b.add(
        "KSampler",
        model=model,
        seed=seed,
        steps=params.steps,
        cfg=params.cfg,
        sampler_name="res_multistep",
        scheduler="simple",
        positive=positive,
        negative=negative,
        latent_image=empty,
        denoise=1.0,
    )
    return b.add("VAEDecode", samples=samples, vae=vae)


def _checkpoint(b: _Builder, params: ComfyImageParams, seed: int) -> list[object]:
    loader = b.add("CheckpointLoaderSimple", ckpt_name=params.model)
    model, clip, vae = loader, _out(loader, 1), _out(loader, 2)
    for lora in params.loras:
        lora_node = b.add(
            "LoraLoader",
            model=model,
            clip=clip,
            lora_name=lora.name,
            strength_model=lora.strength,
            strength_clip=lora.strength,
        )
        model, clip = lora_node, _out(lora_node, 1)
    positive = b.add("CLIPTextEncode", clip=clip, text=params.prompt)
    negative = b.add("CLIPTextEncode", clip=clip, text=params.negativePrompt)
    empty = b.add("EmptyLatentImage", width=params.width, height=params.height, batch_size=1)
    samples = b.add(
        "KSampler",
        model=model,
        seed=seed,
        steps=params.steps,
        cfg=params.cfg,
        sampler_name="dpmpp_2m",
        scheduler="karras",
        positive=positive,
        negative=negative,
        latent_image=empty,
        denoise=1.0,
    )
    return b.add("VAEDecode", samples=samples, vae=vae)


def _qwen_edit(b: _Builder, params: ComfyImageParams, references: Sequence[str], seed: int) -> list[object]:
    if not references:
        raise CapabilityFailedError("Qwen Image Edit needs the image to edit.", code=COMFYUI_FAILED)
    model = _model_loras(b, _load_unet(b, params), params)
    model = b.add("ModelSamplingAuraFlow", model=model, shift=3.1)
    model = b.add("CFGNorm", model=model, strength=1.0)
    clip = _load_encoder(b, params.textEncoder or QWEN_TEXT_ENCODER, "qwen_image")
    vae = b.add("VAELoader", vae_name=QWEN_VAE)
    images: dict[str, object] = {}
    first_scaled: list[object] | None = None
    for index, name in enumerate(references[:3], start=1):
        scaled = b.add("FluxKontextImageScale", image=b.add("LoadImage", image=name))
        first_scaled = first_scaled or scaled
        images[f"image{index}"] = scaled
    assert first_scaled is not None
    positive = b.add("TextEncodeQwenImageEditPlus", clip=clip, prompt=params.prompt, vae=vae, **images)
    negative = b.add("TextEncodeQwenImageEditPlus", clip=clip, prompt=params.negativePrompt, vae=vae, **images)
    positive = b.add("FluxKontextMultiReferenceLatentMethod", conditioning=positive, reference_latents_method="index_timestep_zero")
    negative = b.add("FluxKontextMultiReferenceLatentMethod", conditioning=negative, reference_latents_method="index_timestep_zero")
    # The edit keeps the first image's size: its latent is the starting canvas.
    latent = b.add("VAEEncode", pixels=first_scaled, vae=vae)
    samples = b.add(
        "KSampler",
        model=model,
        seed=seed,
        steps=params.steps,
        cfg=params.cfg,
        sampler_name="euler",
        scheduler="simple",
        positive=positive,
        negative=negative,
        latent_image=latent,
        denoise=1.0,
    )
    return b.add("VAEDecode", samples=samples, vae=vae)


def _flux3_klein(b: _Builder, params: ComfyImageParams, references: Sequence[str], seed: int) -> list[object]:
    """OSM: FLUX 3 Klein. Like FLUX.2 Klein (references as reference latents), sampled with ComfyUI's
    own schedule for the model."""
    model = _model_loras(b, _load_unet(b, params), params)
    clip = _load_encoder(b, params.textEncoder or FLUX3_TEXT_ENCODER, "flux3")
    vae = b.add("VAELoader", vae_name=KLEIN_VAE)
    positive = b.add("CLIPTextEncode", clip=clip, text=params.prompt)
    if params.cfg > 1.0:
        negative = b.add("CLIPTextEncode", clip=clip, text=params.negativePrompt)
    else:
        negative = b.add("ConditioningZeroOut", conditioning=positive)
    for name in references:
        scaled = b.add("ImageScaleToTotalPixels", image=b.add("LoadImage", image=name), upscale_method="lanczos",
                       megapixels=1.0, resolution_steps=16)
        latent = b.add("VAEEncode", pixels=scaled, vae=vae)
        positive = b.add("ReferenceLatent", conditioning=positive, latent=latent)
        negative = b.add("ReferenceLatent", conditioning=negative, latent=latent)
    empty = b.add("EmptyFlux2LatentImage", width=params.width, height=params.height, batch_size=1)
    samples = b.add("KSampler", model=model, seed=seed, steps=params.steps, cfg=params.cfg, sampler_name="euler",
                    scheduler="simple", positive=positive, negative=negative, latent_image=empty, denoise=1.0)
    return b.add("VAEDecode", samples=samples, vae=vae)


def _qwen_image_21(b: _Builder, params: ComfyImageParams, references: Sequence[str], seed: int, turbo: str | None) -> list[object]:
    """OSM: Qwen Image 2.1. Its encoder node reads the references and splices their latents in. With
    `turbo` (fast mode) the 8-step Turbo LoRA runs at strength 1, 8 steps, cfg 1 with euler, as its card says."""
    model = _load_unet(b, params)
    if turbo is not None:
        model = b.add("LoraLoaderModelOnly", model=model, lora_name=turbo, strength_model=1.0)
    model = _model_loras(b, model, params)
    steps, cfg, sampler = (FAST_LORAS["qwen-image-21"][1], 1.0, "euler") if turbo else (params.steps, params.cfg, "er_sde")
    clip = _load_encoder(b, params.textEncoder or QWEN21_TEXT_ENCODER, "qwen_image")
    vae = b.add("VAELoader", vae_name=QWEN21_VAE)
    images = {f"images.image_{index}": b.add("LoadImage", image=name) for index, name in enumerate(references, start=1)}
    encode = b.add("TextEncodeQwenImage21", clip=clip, prompt=params.prompt, negative_prompt=params.negativePrompt,
                   vae=vae, resolution=1024, **images)
    empty = b.add("EmptyLatentImage", width=params.width, height=params.height, batch_size=1)
    samples = b.add("KSampler", model=model, seed=seed, steps=steps, cfg=cfg, sampler_name=sampler,
                    scheduler="simple", positive=encode, negative=_out(encode, 1), latent_image=empty, denoise=1.0)
    return b.add("VAEDecode", samples=samples, vae=vae)


def plan_graph(params: ComfyImageParams, references: Sequence[str], seed: int, loras: Sequence[str] = ()) -> Graph:
    """The ComfyUI API workflow for one image. ``references`` are names ComfyUI's LoadImage takes;
    ``loras`` are ComfyUI's LoRA files (for the family's speed LoRA in fast mode)."""
    if params.family in ("sd15", "sdxl") and params.source != "checkpoints":
        raise CapabilityFailedError("SD 1.5 and SDXL models load as checkpoints.", code=COMFYUI_FAILED)
    if params.family not in ("sd15", "sdxl") and params.source == "checkpoints":
        raise CapabilityFailedError(f"{FAMILIES[params.family].label} does not load as a checkpoint.", code=COMFYUI_FAILED)
    b = _Builder()
    if params.family == "flux2-klein":
        image = _klein(b, params, references, seed)
    elif params.family == "z-image":
        image = _z_image(b, params, seed)
    elif params.family == "qwen-image-edit":
        image = _qwen_edit(b, params, references, seed)
    elif params.family == "flux3-klein":
        image = _flux3_klein(b, params, references, seed)
    elif params.family == "qwen-image-21":
        image = _qwen_image_21(b, params, references, seed, speed_lora(params.family, loras) if params.fast else None)
    else:
        image = _checkpoint(b, params, seed)
    b.add("SaveImage", images=image, filename_prefix=OUTPUT_PREFIX)
    return b.graph


class ComfyImageExecutor:
    def __init__(
        self,
        assets: AssetResolver,
        client: Callable[[], ComfyUIClient | None],
        base_url: Callable[[], str],
        pick_seed: Callable[[int | None], int],
        free_gpu: Callable[[], None] = lambda: None,
        on_failure: Callable[[str, str], None] = lambda generation_id, message: None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._assets = assets
        self._client = client
        self._base_url = base_url
        self._pick_seed = pick_seed
        self._free_gpu = free_gpu
        self._on_failure = on_failure
        self._clock = clock

    def validate_params(self, spec: Mapping[str, object], *, contract_version: int) -> None:
        if contract_version != _SUPPORTED_CONTRACT_VERSION:
            raise ValueError(f"comfy-image does not support contract_version {contract_version}")
        _params_from_spec(spec)
        _inputs_from_spec(spec)

    def plan_outputs(self, generation: GenerationRecord) -> tuple[OutputPlan, ...]:
        self.validate_params(generation.spec, contract_version=generation.contract_version)
        return (IMAGE_OUTPUT_PLAN,)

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
            raise ValueError("comfy-image requires a single 'output' allocation")
        reference_paths = [
            require_existing_asset(
                self._assets, ref.assetId, media_kind="image", unavailable="a reference image is no longer available"
            ).path
            for ref in inputs.references
        ]
        client = self._client()
        if client is None:
            raise CapabilityFailedError("ComfyUI images are not available in this build.", code=COMFYUI_UNAVAILABLE)
        base_url = self._base_url()
        session.set_progress("preparing", 1)
        try:
            references = [client.upload_image(base_url, path) for path in reference_paths]
            loras = client.list_models(base_url, "loras") if params.fast and params.family in FAST_LORAS else ()
        except ComfyUIError as exc:
            raise CapabilityFailedError(str(exc), code=COMFYUI_UNAVAILABLE) from exc
        graph = plan_graph(params, references, self._pick_seed(params.seed), loras)
        session.raise_if_cancelled()
        # ComfyUI shares the GPUs with OSM, so OSM lets go of its resident model first.
        self._free_gpu()
        session.start_api()
        # From here the job holds the shared generation slot; it must end it, or the queue stalls.
        try:
            self._run(client, base_url, graph, outputs[0].dest_path, generation.id, session)
        except Exception as exc:
            session.fail(exc.detail if isinstance(exc, CapabilityFailedError) else str(exc))
            raise
        session.set_progress("complete", 100)
        session.complete(outputs[0].dest_path)
        return None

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
        logger.info("Image Studio %s: ComfyUI prompt %s", generation_id, prompt_id)
        run = self._follow(client, base_url, prompt_id, session)
        if not run.images:
            raise CapabilityFailedError("ComfyUI finished without an image.", code=COMFYUI_FAILED)
        session.set_progress("downloading", 97)
        try:
            client.download(base_url, run.images[0], dest_path)
        except ComfyUIError as exc:
            raise CapabilityFailedError(str(exc), code=COMFYUI_FAILED) from exc

    def _follow(self, client: ComfyUIClient, base_url: str, prompt_id: str, session: JobSession) -> ComfyRun:
        """Wait for the prompt to end. Cancels it at ComfyUI when OSM cancels."""
        last_answer = self._clock()
        while True:
            if session.wait_cancelled(POLL_SECONDS):
                client.cancel(base_url, prompt_id)
                raise GenerationCancelledError()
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
                raise CapabilityFailedError(run.error or "ComfyUI could not finish the image.", code=COMFYUI_FAILED)
            if run.state == "missing":
                raise CapabilityFailedError(
                    "ComfyUI no longer knows this image job (it may have restarted).", code=COMFYUI_FAILED
                )
            session.set_progress("queued" if run.state == "queued" else "inference", 4 if run.state == "queued" else 50)


def _params_from_spec(spec: Mapping[str, object]) -> ComfyImageParams:
    return model_from_spec(spec, "params", ComfyImageParams)


def _inputs_from_spec(spec: Mapping[str, object]) -> ComfyImageInputs:
    return model_from_spec(spec, "inputs", ComfyImageInputs)
