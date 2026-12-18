"""OSM: the Images page. ComfyUI image models (services/features/image/comfy_image) and Z-Image LoRAs."""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from PIL import Image

from api_types import ComfyImageModelSource, ComfyImageParams, ImageLoraChoice
from handlers.image_studio_handler import IMAGE_LORAS_DIRNAME, resolve_z_image_lora
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError
from services.comfyui.comfyui_client import ComfyRun, ComfyUIError
from services.features.image.comfy_image import ComfyImageExecutor, Graph, family_defaults, family_of, image_loras, plan_graph
from services.features.image.text_to_image import IMAGE_OUTPUT_PLAN
from services.generation_queue.types import OutputAllocation
from services.records import GenerationRecord
from tests.fakes.generation import FakeJobSession
from tests.fakes.services import FakeComfyUIClient
from tests.http_error_assertions import assert_http_error

# --- Which model files are image models --------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source"),
    [
        ("wan2.2_t2v_high_noise_14B_fp8.safetensors", "diffusion_models"),
        ("ltx-2.3-22b-distilled-1.1.safetensors", "diffusion_models"),
        ("h3_dit_bf16.safetensors", "diffusion_models"),
        ("sam3.1.safetensors", "checkpoints"),
    ],
)
def test_video_and_segmentation_models_are_not_offered_as_image_models(
    name: str, source: ComfyImageModelSource
) -> None:
    assert family_of(name, source) is None


@pytest.mark.parametrize(
    ("name", "source", "family"),
    [
        ("flux-2-klein-4b.safetensors", "diffusion_models", "flux2-klein"),
        ("z_image_nsfw_v2-Q8_0.gguf", "unet_gguf", "z-image"),
        ("z-image-turbo-bf16.safetensors", "diffusion_models", "z-image"),
        ("flux2-klein-9b-Q5_K_M.gguf", "unet_gguf", "flux2-klein"),
        ("qwen_image_edit_2511_int8_convrot.safetensors", "diffusion_models", "qwen-image-edit"),
        ("juggernautXL_v9.safetensors", "checkpoints", "sdxl"),
        ("FaceGen.safetensors", "checkpoints", "sd15"),
    ],
)
def test_image_models_are_put_in_their_family(name: str, source: ComfyImageModelSource, family: str) -> None:
    assert family_of(name, source) == family


# OSM 1, 2
@pytest.mark.parametrize(
    ("name", "source", "family"),
    [
        ("flux3_image_klein_sd_int8_convrot.safetensors", "diffusion_models", "flux3-klein"),
        ("FLUX-3-Image-Klein-Q8_0.gguf", "unet_gguf", "flux3-klein"),
        ("qwen-image-2.1-step90000-Q8_0.gguf", "unet_gguf", "qwen-image-21"),
        ("qwen_image_2.1_int8_convrot.safetensors", "diffusion_models", "qwen-image-21"),
        ("chatrlabs_qwen_image21_step90000_bf16.safetensors", "diffusion_models", "qwen-image-21"),
    ],
)
def test_flux3_klein_and_qwen_image_21_get_their_own_family(name: str, source: ComfyImageModelSource, family: str) -> None:
    """Bug: they are hidden, or put in FLUX.2 Klein / Qwen Image Edit and run with the wrong encoder."""
    assert family_of(name, source) == family


# OSM 8
@pytest.mark.parametrize("name", ["flux3_t2v_bf16.safetensors", "flux3_video_dev_int8.safetensors"])
def test_flux3_video_models_are_still_not_image_models(name: str) -> None:
    assert family_of(name, "diffusion_models") is None


# --- Workflows ---------------------------------------------------------------------------------


def _params(**fields: object) -> ComfyImageParams:
    base: dict[str, object] = {
        "prompt": "a lighthouse at dusk",
        "negativePrompt": "blurry",
        "model": "flux-2-klein-4b.safetensors",
        "family": "flux2-klein",
        "source": "diffusion_models",
        "width": 768,
        "height": 1344,
        "steps": 4,
        "cfg": 1.0,
    }
    base.update(fields)
    return ComfyImageParams.model_validate(base)


def _nodes(graph: Graph, class_type: str) -> list[str]:
    return [node_id for node_id, node in graph.items() if node["class_type"] == class_type]


def _input(graph: Graph, node_id: str, name: str) -> object:
    inputs = graph[node_id]["inputs"]
    assert isinstance(inputs, dict)
    return inputs[name]  # pyright: ignore[reportUnknownVariableType]


def _upstream(graph: Graph, node_id: str, name: str) -> str:
    """The node an input is wired to."""
    link = _input(graph, node_id, name)
    assert isinstance(link, list)
    return str(link[0])  # pyright: ignore[reportUnknownArgumentType]


def _chain(graph: Graph, node_id: str, name: str, class_type: str, through: str | None = None) -> list[str]:
    """Follow one input back through every node of class_type (entering each by ``through``), nearest first."""
    found: list[str] = []
    current = _upstream(graph, node_id, name)
    while graph[current]["class_type"] == class_type:
        found.append(current)
        current = _upstream(graph, current, through or name)
    return found


def test_sd15_loras_apply_to_the_model_and_the_text_encoder() -> None:
    params = _params(
        model="FaceGen.safetensors",
        family="sd15",
        source="checkpoints",
        steps=25,
        cfg=7.0,
        loras=[ImageLoraChoice(name="detail.safetensors", strength=0.6), ImageLoraChoice(name="film.safetensors")],
    )
    graph = plan_graph(params, [], seed=5)
    sampler = _nodes(graph, "KSampler")[0]

    model_loras = _chain(graph, sampler, "model", "LoraLoader")
    assert [_input(graph, n, "lora_name") for n in reversed(model_loras)] == ["detail.safetensors", "film.safetensors"]
    assert graph[_upstream(graph, model_loras[-1], "model")]["class_type"] == "CheckpointLoaderSimple"
    for side in ("positive", "negative"):
        encoder = _upstream(graph, sampler, side)
        assert _upstream(graph, encoder, "clip") == model_loras[0]
        assert _input(graph, encoder, "clip") == [model_loras[0], 1]


def test_klein_reference_images_condition_both_sides_of_the_guidance() -> None:
    graph = plan_graph(_params(cfg=2.0), ["osm/mari.png", "osm/dale.png"], seed=5)
    guider = _nodes(graph, "CFGGuider")[0]
    loaded = {_input(graph, n, "image") for n in _nodes(graph, "LoadImage")}
    assert loaded == {"osm/mari.png", "osm/dale.png"}

    for side in ("positive", "negative"):
        references = _chain(graph, guider, side, "ReferenceLatent", through="conditioning")
        assert len(references) == 2
        encoded = {_upstream(graph, n, "latent") for n in references}
        assert encoded == set(_nodes(graph, "VAEEncode"))


def test_klein_above_cfg_1_encodes_the_negative_prompt() -> None:
    graph = plan_graph(_params(cfg=2.5, negativePrompt="text, watermark"), [], seed=5)
    negative = _upstream(graph, _nodes(graph, "CFGGuider")[0], "negative")
    assert graph[negative]["class_type"] == "CLIPTextEncode"
    assert _input(graph, negative, "text") == "text, watermark"


def test_klein_at_cfg_1_builds_no_negative_prompt() -> None:
    graph = plan_graph(_params(cfg=1.0, negativePrompt="text, watermark"), [], seed=5)
    negative = _upstream(graph, _nodes(graph, "CFGGuider")[0], "negative")
    assert graph[negative]["class_type"] == "ConditioningZeroOut"
    assert all(_input(graph, n, "text") != "text, watermark" for n in _nodes(graph, "CLIPTextEncode"))


def test_z_image_loads_its_encoder_vae_and_sampler() -> None:
    params = _params(model="z_image_nsfw_v2-Q8_0.gguf", family="z-image", source="unet_gguf", steps=8)
    graph = plan_graph(params, [], seed=5)
    sampler = _nodes(graph, "KSampler")[0]

    assert _input(graph, sampler, "sampler_name") == "res_multistep"
    shifted = _upstream(graph, sampler, "model")
    assert graph[shifted]["class_type"] == "ModelSamplingAuraFlow"
    assert graph[_upstream(graph, shifted, "model")]["class_type"] == "UnetLoaderGGUF"
    encoder = _upstream(graph, _upstream(graph, sampler, "positive"), "clip")
    assert graph[encoder]["class_type"] == "CLIPLoader"
    assert (_input(graph, encoder, "clip_name"), _input(graph, encoder, "type")) == ("qwen_3_4b.safetensors", "lumina2")
    decode = _nodes(graph, "VAEDecode")[0]
    assert _input(graph, _upstream(graph, decode, "vae"), "vae_name") == "z_image_turbo_vae.safetensors"


def _encoder_of(graph: Graph, encode: str) -> tuple[object, object]:
    loader = _upstream(graph, encode, "clip")
    return _input(graph, loader, "clip_name"), _input(graph, loader, "type")


def _vae_of(graph: Graph) -> object:
    return _input(graph, _upstream(graph, _nodes(graph, "VAEDecode")[0], "vae"), "vae_name")


def _flux3(**fields: object) -> ComfyImageParams:
    return _params(model="flux3_image_klein_sd_int8_convrot.safetensors", family="flux3-klein", steps=16, **fields)


def _qwen21(**fields: object) -> ComfyImageParams:
    base: dict[str, object] = {"model": "qwen-image-2.1-step90000-Q8_0.gguf", "family": "qwen-image-21", "source": "unet_gguf",
                               "steps": 35, "cfg": 5.0, "width": 832, "height": 1216}
    base.update(fields)
    return _params(**base)


# OSM 3
def test_flux3_klein_loads_its_own_encoder_type_and_the_flux2_vae() -> None:
    graph = plan_graph(_flux3(), [], seed=5)
    sampler = _nodes(graph, "KSampler")[0]
    assert _encoder_of(graph, _upstream(graph, sampler, "positive")) == ("qwen3vl_4b_fp8_scaled.safetensors", "flux3")
    assert _vae_of(graph) == "flux2-vae.safetensors"
    assert graph[_upstream(graph, sampler, "latent_image")]["class_type"] == "EmptyFlux2LatentImage"


# OSM 4
def test_flux3_klein_reference_images_condition_both_sides() -> None:
    graph = plan_graph(_flux3(cfg=2.0), ["osm/mari.png", "osm/dale.png"], seed=5)
    sampler = _nodes(graph, "KSampler")[0]
    assert {_input(graph, n, "image") for n in _nodes(graph, "LoadImage")} == {"osm/mari.png", "osm/dale.png"}
    for side in ("positive", "negative"):
        references = _chain(graph, sampler, side, "ReferenceLatent", through="conditioning")
        assert len(references) == 2
        assert {_upstream(graph, n, "latent") for n in references} == set(_nodes(graph, "VAEEncode"))


# OSM 5
def test_qwen_image_21_uses_the_chosen_size_and_the_negative_prompt() -> None:
    graph = plan_graph(_qwen21(negativePrompt="blurry, extra fingers"), [], seed=5)
    sampler = _nodes(graph, "KSampler")[0]
    latent = _upstream(graph, sampler, "latent_image")
    assert (_input(graph, latent, "width"), _input(graph, latent, "height")) == (832, 1216)
    encode = _upstream(graph, sampler, "positive")
    assert graph[encode]["class_type"] == "TextEncodeQwenImage21"
    assert _input(graph, sampler, "negative") == [encode, 1]
    assert _input(graph, encode, "negative_prompt") == "blurry, extra fingers"
    assert (_input(graph, sampler, "steps"), _input(graph, sampler, "cfg")) == (35, 5.0)


# OSM 6
def test_qwen_image_21_reference_images_reach_its_encoder_with_the_vae() -> None:
    graph = plan_graph(_qwen21(), ["osm/mari.png", "osm/dale.png"], seed=5)
    encode = _nodes(graph, "TextEncodeQwenImage21")[0]
    loads = [_input(graph, _upstream(graph, encode, f"images.image_{i}"), "image") for i in (1, 2)]
    assert loads == ["osm/mari.png", "osm/dale.png"]
    assert _upstream(graph, encode, "vae") == _upstream(graph, _nodes(graph, "VAEDecode")[0], "vae")


# OSM 7
def test_qwen_image_21_loads_its_encoder_and_vae() -> None:
    graph = plan_graph(_qwen21(), [], seed=5)
    encode = _nodes(graph, "TextEncodeQwenImage21")[0]
    assert _encoder_of(graph, encode) == ("qwen3vl_8b_int8_convrot.safetensors", "qwen_image")
    assert _vae_of(graph) == "qwen_image_2.1_vae_bf16.safetensors"
    assert graph[_upstream(graph, _nodes(graph, "KSampler")[0], "model")]["class_type"] == "UnetLoaderGGUF"


# --- Create ------------------------------------------------------------------------------------

_CREATE = "/api/generations/comfy-image"


def _image_asset(client, tmp_path: Path, name: str = "ref.png") -> str:
    path = tmp_path / name
    Image.new("RGB", (32, 32), "red").save(path)
    response = client.post("/api/assets", json={"path": str(path)})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _body(references: list[str], **params: object) -> dict[str, object]:
    return {
        "params": _params(**params).model_dump(mode="json"),
        "inputs": {"references": [{"assetId": a} for a in references]},
    }


def test_qwen_edit_without_an_image_is_refused(client) -> None:
    body = _body([], model="qwen_image_edit_2511_int8_convrot.safetensors", family="qwen-image-edit", cfg=4.0)
    assert_http_error(
        client.post(_CREATE, json=body),
        status_code=422,
        code="INVALID_GENERATION_SPEC",
        message="This model edits an image: add the image to edit.",
    )


def test_sd15_with_reference_images_is_refused(client, tmp_path: Path) -> None:
    ref = _image_asset(client, tmp_path)
    body = _body([ref], model="FaceGen.safetensors", family="sd15", source="checkpoints", cfg=7.0)
    assert_http_error(
        client.post(_CREATE, json=body),
        status_code=422,
        code="INVALID_GENERATION_SPEC",
        message="This model does not take reference images.",
    )


def test_klein_with_a_reference_image_is_queued(client, tmp_path: Path) -> None:
    ref = _image_asset(client, tmp_path)
    response = client.post(_CREATE, json=_body([ref]))
    assert response.status_code == 200, response.text
    assert response.json()["feature"] == "comfy-image"


# --- Running on ComfyUI ------------------------------------------------------------------------


class _Run:
    """One executor run against the fake ComfyUI, with a clock that moves step_seconds per read."""

    def __init__(self, test_state, tmp_path: Path, fake: FakeComfyUIClient, step_seconds: float = 0) -> None:
        self.fake = fake
        self.now = 0.0

        def clock() -> float:
            self.now += step_seconds
            return self.now

        self.failures: list[tuple[str, str]] = []
        self.output = tmp_path / "out.png"
        self.executor = ComfyImageExecutor(
            test_state._store,  # pyright: ignore[reportPrivateUsage]
            client=lambda: fake,
            base_url=lambda: "http://comfy.test",
            pick_seed=lambda seed: 7 if seed is None else seed,
            on_failure=lambda generation_id, message: self.failures.append((generation_id, message)),
            clock=clock,
        )

    def execute(self, session: FakeJobSession, spec: dict[str, object] | None = None) -> None:
        record = GenerationRecord(
            id="img-1",
            feature="comfy-image",
            contract_version=1,
            status="running",
            spec=spec or _body([]),  # pyright: ignore[reportArgumentType]
            created_at=0,
            queued_at=0,
            attempt_count=1,
            outputs=(),
        )
        allocation = OutputAllocation(plan=IMAGE_OUTPUT_PLAN, asset_id="out", dest_path=str(self.output))
        self.executor.execute(record, (allocation,), session)


def test_a_comfyui_failure_keeps_its_reason_for_the_page(test_state, tmp_path: Path) -> None:
    fake = FakeComfyUIClient()
    fake.runs = [ComfyRun(state="failed", error="LoraLoaderModelOnly: Value not in list: missing.safetensors")]
    run = _Run(test_state, tmp_path, fake)
    with pytest.raises(CapabilityFailedError):
        run.execute(FakeJobSession())
    assert run.failures == [("img-1", "LoraLoaderModelOnly: Value not in list: missing.safetensors")]
    assert not run.output.exists()


def test_the_failure_endpoint_returns_the_kept_reason(client, test_state) -> None:
    test_state.image_studio.record_failure("img-9", "ComfyUI ran out of memory")
    assert client.get("/api/image-studio/failures/img-9").json() == {"message": "ComfyUI ran out of memory"}
    assert client.get("/api/image-studio/failures/other").json() == {"message": None}


class _CancelAfterSubmit(FakeJobSession):
    """Not cancelled until the prompt reaches ComfyUI, as when the user cancels a running image."""

    def __init__(self, fake: FakeComfyUIClient) -> None:
        super().__init__("img-1")
        self._fake = fake

    def raise_if_cancelled(self) -> None:
        return None

    def wait_cancelled(self, timeout: float) -> bool:
        return "submit" in self._fake.calls


def test_cancel_in_osm_cancels_the_prompt_in_comfyui(test_state, tmp_path: Path) -> None:
    fake = FakeComfyUIClient()
    fake.runs = [ComfyRun(state="running")]
    run = _Run(test_state, tmp_path, fake)
    with pytest.raises(GenerationCancelledError):
        run.execute(_CancelAfterSubmit(fake))
    assert fake.cancelled == ["prompt-1"]


def test_a_slow_status_check_is_retried_instead_of_failing_the_image(test_state, tmp_path: Path) -> None:
    fake = FakeComfyUIClient()
    timeout = ComfyUIError("ComfyUI is not reachable at http://127.0.0.1:8188.")
    finished = FakeComfyUIClient().runs[0]
    fake.runs = [timeout, timeout, finished]
    run = _Run(test_state, tmp_path, fake, step_seconds=30)
    run.execute(FakeJobSession())
    assert run.output.read_bytes() == b"comfy image"
    assert fake.cancelled == []


def test_ten_minutes_without_an_answer_fails_the_image_and_cancels_it(test_state, tmp_path: Path) -> None:
    fake = FakeComfyUIClient()
    fake.runs = [ComfyUIError("ComfyUI is not reachable at http://127.0.0.1:8188.")]
    run = _Run(test_state, tmp_path, fake, step_seconds=200)
    with pytest.raises(CapabilityFailedError) as caught:
        run.execute(FakeJobSession())
    assert "No answer for 10 minutes" in caught.value.detail
    assert fake.cancelled == ["prompt-1"]


# --- Z-Image LoRAs -----------------------------------------------------------------------------


def test_a_z_image_lora_name_cannot_reach_outside_the_image_loras_folder(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    (models_dir / IMAGE_LORAS_DIRNAME).mkdir(parents=True)
    (models_dir / IMAGE_LORAS_DIRNAME / "style.safetensors").write_bytes(b"x")
    (models_dir / "secret.safetensors").write_bytes(b"x")

    assert resolve_z_image_lora(models_dir, "../secret.safetensors") is None
    assert resolve_z_image_lora(models_dir, "..\\secret.safetensors") is None
    assert resolve_z_image_lora(models_dir, str((models_dir / "secret.safetensors").resolve())) is None
    assert resolve_z_image_lora(models_dir, "style.safetensors") == (
        models_dir / IMAGE_LORAS_DIRNAME / "style.safetensors"
    ).resolve()


def test_a_lora_with_the_fal_provider_is_refused(client, test_state) -> None:
    test_state.state.app_settings.fal_api_key = "fal-key"
    response = client.post(
        "/api/generations/text-to-image",
        json={"params": {"prompt": "a red fox", "provider": "fal", "loras": [{"name": "style.safetensors"}]}},
    )
    assert_http_error(
        response, status_code=422, code="INVALID_GENERATION_SPEC", message="LoRAs work with the local Z-Image only."
    )


def _await_done(client, generation_id: str) -> dict:
    deadline = time.monotonic() + 5
    while True:
        body = client.get(f"/api/generations/{generation_id}").json()
        if body["status"] in ("succeeded", "failed", "cancelled"):
            return body
        assert time.monotonic() < deadline, body["status"]
        time.sleep(0.02)


def test_a_job_without_loras_runs_with_none_after_a_job_with_one(
    client, test_state, fake_services, create_fake_model_files
) -> None:
    create_fake_model_files(include_zit=True)
    lora = test_state.config.default_models_dir / IMAGE_LORAS_DIRNAME / "style.safetensors"
    lora.parent.mkdir(parents=True)
    lora.write_bytes(b"x")
    pipeline = fake_services.image_generation_pipeline

    def run(**params: object) -> None:
        created = client.post(
            "/api/generations/text-to-image",
            json={"params": {"prompt": "a red fox", "provider": "local", **params}},
        )
        assert created.status_code == 200, created.text
        assert _await_done(client, created.json()["id"])["status"] == "succeeded"

    run(loras=[{"name": "style.safetensors", "strength": 0.8}])
    assert pipeline.loras == ((str(lora.resolve()), 0.8),)
    run()
    assert pipeline.loras == ()


# --- OSM: Qwen Image 2.1 fast mode (chatrlabs 8-step Turbo LoRA) --------------------------------

TURBO = "chatrlabs-omni-turbo-8step-fp32.safetensors"


def _model_loras(graph: Graph, sampler: str) -> list[tuple[object, object]]:
    return [(_input(graph, n, "lora_name"), _input(graph, n, "strength_model"))
            for n in reversed(_chain(graph, sampler, "model", "LoraLoaderModelOnly"))]


# OSM fast 1
def test_qwen_image_21_fast_runs_the_turbo_lora_at_8_steps_cfg_1_with_euler() -> None:
    style = ImageLoraChoice(name="style.safetensors", strength=0.7)
    graph = plan_graph(_qwen21(fast=True, loras=[style]), [], seed=5, loras=[TURBO, "style.safetensors"])
    sampler = _nodes(graph, "KSampler")[0]
    assert (TURBO, 1.0) in _model_loras(graph, sampler)
    assert ("style.safetensors", 0.7) in _model_loras(graph, sampler)
    assert (_input(graph, sampler, "steps"), _input(graph, sampler, "cfg"), _input(graph, sampler, "sampler_name")) == (8, 1.0, "euler")


def test_a_qwen_image_21_job_finds_the_turbo_lora_in_comfyui(test_state, tmp_path: Path) -> None:
    """Fast 1, through the job: OSM must read ComfyUI's LoRA list to find the Turbo LoRA."""
    fake = FakeComfyUIClient()
    fake.folders = {"loras": (TURBO, "style.safetensors")}
    spec = _body([], model="qwen-image-2.1-step90000-Q8_0.gguf", family="qwen-image-21", source="unet_gguf", steps=35, cfg=5.0, fast=True)
    _Run(test_state, tmp_path, fake).execute(FakeJobSession(), spec)
    graph = fake.submitted[0]
    assert any(node["inputs"].get("lora_name") == TURBO for node in graph.values())  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]


# OSM fast 2
@pytest.mark.parametrize(("fast", "installed"), [(False, [TURBO]), (True, [])])
def test_qwen_image_21_without_fast_or_without_the_lora_runs_35_steps_and_no_turbo(fast: bool, installed: list[str]) -> None:
    graph = plan_graph(_qwen21(fast=fast), [], seed=5, loras=installed)
    sampler = _nodes(graph, "KSampler")[0]
    assert all(name != TURBO for name, _ in _model_loras(graph, sampler))
    assert (_input(graph, sampler, "steps"), _input(graph, sampler, "cfg"), _input(graph, sampler, "sampler_name")) == (35, 5.0, "er_sde")


# OSM fast 3
def test_the_turbo_lora_is_not_offered_as_a_style_lora() -> None:
    assert image_loras([TURBO, "klein_style.safetensors"]) == ["klein_style.safetensors"]


# OSM fast 4
@pytest.mark.parametrize("installed", [[TURBO], []])
def test_fast_is_offered_for_qwen_image_21_only_when_the_turbo_lora_is_installed(installed: list[str]) -> None:
    fast = {f.family: (f.fastAvailable, f.fastSteps) for f in family_defaults([], installed)}
    assert fast["qwen-image-21"] == ((True, 8) if installed else (False, 8))
    assert not any(available for family, (available, _) in fast.items() if family != "qwen-image-21")


# OSM fast 5
def test_fast_does_not_change_another_models_job() -> None:
    graph = plan_graph(_params(fast=True), [], seed=5, loras=[TURBO])
    assert all(_input(graph, n, "lora_name") != TURBO for n in _nodes(graph, "LoraLoaderModelOnly"))
    assert _nodes(graph, "Flux2Scheduler") and _input(graph, _nodes(graph, "Flux2Scheduler")[0], "steps") == 4
