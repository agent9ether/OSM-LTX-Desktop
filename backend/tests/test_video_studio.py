"""OSM: the Videos page and storyboard ComfyUI models (services/features/video/comfy_video.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from api_types import ComfyVideoModelSource, ComfyVideoParams
from inference.errors import CapabilityFailedError
from inference.interrupt import GenerationCancelledError
from services.comfyui.comfyui_client import ComfyOutputImage, ComfyRun
from services.comfyui.comfyui_client_impl import run_from_history
from services.comfyui.graph import Graph
from services.features.video.comfy_video import (
    COMFYUI_LOW_MEMORY,
    LTX_AUDIO_VAE,
    RAM_FLOOR_GB,
    REUSE_MARGIN_GB,
    ROOM_WAIT_TRIES,
    ComfyVideoExecutor,
    catalog_models,
    family_of,
    frame_count,
    min_free_ram_gb,
    plan_video,
    video_loras,
)
from services.features.video.text_to_video import VIDEO_OUTPUT_PLAN
from services.generation_queue.types import OutputAllocation
from services.records import GenerationRecord
from tests.fakes.generation import FakeJobSession
from tests.fakes.services import FakeComfyUIClient
from tests.http_error_assertions import assert_http_error

WAN22_LORAS = [
    "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors",
    "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors",
    "lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank64_bf16.safetensors",
    "lightx2v_I2V_14B_480p_cfg_step_distill_rank64_bf16.safetensors",
    "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors",
]

# --- Which files are video models -------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "wan2.2_animate_14B_int8_convrot.safetensors",
        "wan2.2_s2v_14B_fp8_scaled.safetensors",
        "wan2.1_vace_1.3B_fp16.safetensors",
        "InfiniteTalk\\Wan2_1-InfiniteTalk-Single_fp16.safetensors",
        "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
        "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf",
    ],
)
def test_special_purpose_and_low_noise_files_are_not_offered(name: str) -> None:
    assert family_of(name) is None


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "wan22-i2v"),
        ("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "wan22-i2v"),
        ("Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", "wan22-t2v"),
        ("wan2.2_ti2v_5B_fp16.safetensors", "wan22-ti2v"),
        ("wan2.1_i2v_480p_14B_fp8_scaled.safetensors", "wan21-i2v"),
        ("nsfw_wan_14b_e15_q4_k.gguf", "wan21-t2v"),
        ("MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf", "h3"),
    ],
)
def test_video_models_are_put_in_their_family(name: str, family: str) -> None:
    assert family_of(name) == family


def test_a_wan22_pair_without_its_low_noise_file_is_not_listed() -> None:
    listed = catalog_models(
        {
            "unet_gguf": (
                "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
                "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf",
                "Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf",
            )
        }
    )
    assert [entry.name for entry in listed] == ["Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"]
    assert listed[0].label == "Wan2.2-I2V-A14B-Q4_K_M (GGUF)"


def test_speed_loras_are_not_offered_as_style_loras() -> None:
    assert video_loras([*WAN22_LORAS, "my_wan_style.safetensors", "pony_style.safetensors"]) == [
        "my_wan_style.safetensors"
    ]


# --- Workflows ---------------------------------------------------------------------------------


def _params(**fields: object) -> ComfyVideoParams:
    base: dict[str, object] = {
        "prompt": "A red boat rocks on calm water",
        "model": "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf",
        "family": "wan22-i2v",
        "source": "unet_gguf",
        "width": 480,
        "height": 832,
        "durationSeconds": 5.0,
    }
    base.update(fields)
    return ComfyVideoParams.model_validate(base)


def _nodes(graph: Graph, class_type: str) -> list[str]:
    return [node_id for node_id, node in graph.items() if node["class_type"] == class_type]


def _input(graph: Graph, node_id: str, name: str) -> object:
    inputs = graph[node_id]["inputs"]
    assert isinstance(inputs, dict)
    return inputs[name]  # pyright: ignore[reportUnknownVariableType]


def _upstream(graph: Graph, node_id: str, name: str) -> str:
    link = _input(graph, node_id, name)
    assert isinstance(link, list)
    return str(link[0])  # pyright: ignore[reportUnknownArgumentType]


def _model_chain(graph: Graph, sampler: str) -> list[tuple[str, object]]:
    """From a sampler's model input back to its loader: (class_type, file) per node."""
    chain: list[tuple[str, object]] = []
    current = _upstream(graph, sampler, "model")
    while True:
        node = graph[current]
        inputs = node["inputs"]
        assert isinstance(inputs, dict)
        chain.append((str(node["class_type"]), inputs.get("lora_name") or inputs.get("unet_name")))  # pyright: ignore[reportUnknownMemberType]
        if "model" not in inputs:
            return chain
        current = _upstream(graph, current, "model")


def test_wan22_loads_its_low_noise_partner_with_each_speed_lora_on_its_own_expert() -> None:
    plan = plan_video(_params(), start_frame="osm/boat.png", references=[], seed=3, loras=WAN22_LORAS)
    first, second = sorted(_nodes(plan.graph, "KSamplerAdvanced"), key=int)
    assert _input(plan.graph, first, "add_noise") == "enable"
    high = _model_chain(plan.graph, first)
    low = _model_chain(plan.graph, second)
    assert ("UnetLoaderGGUF", "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf") in high
    assert ("LoraLoaderModelOnly", WAN22_LORAS[0]) in high
    assert ("UnetLoaderGGUF", "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf") in low
    assert ("LoraLoaderModelOnly", WAN22_LORAS[1]) in low
    assert _input(plan.graph, first, "steps") == 4
    assert _input(plan.graph, first, "end_at_step") == _input(plan.graph, second, "start_at_step") == 2


def test_fast_wan21_runs_its_speed_lora_at_4_steps_cfg_1_with_lcm() -> None:
    params = _params(model="nsfw_wan_14b_e15_q4_k.gguf", family="wan21-t2v", width=832, height=480)
    plan = plan_video(params, start_frame=None, references=[], seed=6, loras=WAN22_LORAS)
    sampler = _nodes(plan.graph, "KSampler")[0]
    assert ("LoraLoaderModelOnly", WAN22_LORAS[2]) in _model_chain(plan.graph, sampler)
    assert (_input(plan.graph, sampler, "steps"), _input(plan.graph, sampler, "cfg")) == (4, 1.0)
    assert _input(plan.graph, sampler, "sampler_name") == "lcm"


@pytest.mark.parametrize(
    ("family", "seconds", "frames"),
    [("wan22-i2v", 5.0, 81), ("wan22-i2v", 3.0, 49), ("wan22-i2v", 30.0, 121), ("h3", 5.2, 124), ("h3", 1.0, 22),
     # OSM 15: LTX takes 8n+1 frames at 24 fps.
     ("ltx25-msr", 5.0, 121), ("ltx25-msr", 3.1, 73), ("ltx25-msr", 30.0, 241)],
)
def test_clip_lengths_become_frame_counts_the_model_takes(family: str, seconds: float, frames: int) -> None:
    assert frame_count(family, seconds) == frames  # pyright: ignore[reportArgumentType]


def _h3_prompt_text(prompt: str) -> str:
    params = _params(prompt=prompt, model="MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf", family="h3", width=544, height=960)
    plan = plan_video(params, start_frame=None, references=["osm/mari.png"], seed=8, loras=WAN22_LORAS)
    text = _input(plan.graph, _nodes(plan.graph, "MiniMaxH3ReferenceToVideo")[0], "prompt")
    assert isinstance(text, str)
    return text


def test_h3_keeps_a_prompt_written_in_its_own_format() -> None:
    own = "subject_definitions:\n<Subject 1> is Mari from <Picture 1>.\n\nsummary:\nShe smiles."
    assert _h3_prompt_text(own) == own


def test_h3_wraps_a_plain_prompt_and_asks_for_no_text_on_screen() -> None:
    text = _h3_prompt_text("Mari smiles in a diner")
    assert text.startswith("subject_definitions:\n<Subject 1>")
    assert "No text, letters, logos or writing anywhere in the frame." in text


# --- Create ------------------------------------------------------------------------------------

_CREATE = "/api/generations/comfy-video"


def _image_asset(client, tmp_path: Path, name: str = "frame.png") -> str:
    path = tmp_path / name
    Image.new("RGB", (32, 32), "red").save(path)
    response = client.post("/api/assets", json={"path": str(path)})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _body(start: str | None = None, references: tuple[str, ...] = (), **params: object) -> dict[str, object]:
    return {
        "params": _params(**params).model_dump(mode="json"),
        "inputs": {
            "startFrame": {"assetId": start} if start else None,
            "references": [{"assetId": a} for a in references],
        },
    }


def test_image_to_video_without_a_start_frame_is_refused(client) -> None:
    assert_http_error(
        client.post(_CREATE, json=_body()),
        status_code=422,
        code="INVALID_GENERATION_SPEC",
        message="Wan 2.2 image-to-video 14B starts from an image: add a start frame.",
    )


def test_text_to_video_with_a_start_frame_is_refused(client, tmp_path: Path) -> None:
    frame = _image_asset(client, tmp_path)
    body = _body(frame, model="nsfw_wan_14b_e15_q4_k.gguf", family="wan21-t2v")
    assert client.post(_CREATE, json=body).status_code == 422


def test_wan_with_reference_images_is_refused(client, tmp_path: Path) -> None:
    frame = _image_asset(client, tmp_path)
    assert client.post(_CREATE, json=_body(frame, references=(frame,))).status_code == 422


def test_h3_without_a_reference_image_is_refused(client) -> None:
    body = _body(model="MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf", family="h3")
    assert client.post(_CREATE, json=body).status_code == 422


def test_image_to_video_with_a_start_frame_is_queued(client, tmp_path: Path) -> None:
    response = client.post(_CREATE, json=_body(_image_asset(client, tmp_path)))
    assert response.status_code == 200, response.text
    assert response.json()["feature"] == "comfy-video"


# --- OSM: LTX 2.5 multi-subject reference (MSR) --------------------------------------------------

LTX = "ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
LTX_GGUF = "ltx-2.5-22b-distilled-Q5_K_M.gguf"
MSR_LORA = "LTX-2.5-Licon-MSR-V2.safetensors"
MSR_NODE = "ComfyUILTX25MSRMultiReferenceGuide"


def _msr(**fields: object) -> ComfyVideoParams:
    return _params(model=LTX, family="ltx25-msr", source="diffusion_models", width=832, height=480, **fields)


def _msr_plan(references: list[str]):
    return plan_video(_msr(), start_frame=None, references=references, seed=3, loras=[MSR_LORA, "wan_style.safetensors"])


# OSM 10
@pytest.mark.parametrize(("loras", "nodes", "listed"), [
    ((MSR_LORA,), {MSR_NODE}, True),
    ((), {MSR_NODE}, False),
    ((MSR_LORA,), set(), False),
])
def test_ltx_models_are_offered_for_msr_only_when_comfyui_has_the_lora_and_the_node(
    client, fake_services, loras, nodes, listed
) -> None:
    fake = fake_services.comfyui_client
    fake.folders = {"diffusion_models": (LTX,), "unet_gguf": (LTX_GGUF,), "loras": loras}
    fake.nodes = nodes
    catalog = client.get("/api/video-studio/catalog").json()
    msr = {entry["name"] for entry in catalog["models"] if entry["family"] == "ltx25-msr"}
    assert msr == ({LTX, LTX_GGUF} if listed else set())


# OSM 11
def test_msr_loads_its_lora_through_the_msr_loader_and_passes_its_slots_to_the_guide() -> None:
    graph = _msr_plan(["osm/a.png"]).graph
    loader = _nodes(graph, "ComfyUILTX25MSRICLoRALoader")
    assert len(loader) == 1 and _input(graph, loader[0], "lora_name") == MSR_LORA
    guide = _nodes(graph, MSR_NODE)[0]
    assert _input(graph, guide, "msr_parameters") == [loader[0], 1]
    guider = _nodes(graph, "CFGGuider")[0]
    assert _input(graph, guider, "model") == [loader[0], 0]
    assert all(_input(graph, n, "lora_name") != MSR_LORA for n in _nodes(graph, "LoraLoaderModelOnly"))


# OSM 12
def test_msr_references_fill_pictures_1_to_4_then_the_background_in_order() -> None:
    names = [f"osm/{n}.png" for n in ("a", "b", "c", "d", "e")]
    graph = _msr_plan(names).graph
    guide = _nodes(graph, MSR_NODE)[0]
    slots = ["pic1", "pic2", "pic3", "pic4", "background"]
    assert [_input(graph, _upstream(graph, guide, slot), "image") for slot in slots] == names


def test_a_sixth_msr_reference_is_refused(client, tmp_path: Path) -> None:
    refs = tuple(_image_asset(client, tmp_path, f"r{i}.png") for i in range(6))
    body = _body(references=refs, model=LTX, family="ltx25-msr", source="diffusion_models")
    assert client.post(_CREATE, json=body).status_code == 422


# OSM 13
def test_h3_still_takes_at_most_3_references(client, tmp_path: Path) -> None:
    refs = tuple(_image_asset(client, tmp_path, f"r{i}.png") for i in range(4))
    body = _body(references=refs, model="MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf", family="h3")
    response = client.post(_CREATE, json=body)
    assert response.status_code == 422
    assert "at most 3 reference images" in response.text


# OSM 14
def test_msr_without_a_reference_is_refused(client) -> None:
    body = _body(model=LTX, family="ltx25-msr", source="diffusion_models")
    response = client.post(_CREATE, json=body)
    assert response.status_code == 422
    assert "needs at least one reference image" in response.text


# OSM 16
def test_an_msr_clip_is_saved_with_the_sound_ltx_makes() -> None:
    graph = _msr_plan(["osm/a.png"]).graph
    concat = _nodes(graph, "LTXVConcatAVLatent")[0]
    assert graph[_upstream(graph, concat, "audio_latent")]["class_type"] == "LTXVEmptyLatentAudio"
    save = _nodes(graph, "VHS_VideoCombine")[0]
    audio = _upstream(graph, save, "audio")
    assert graph[audio]["class_type"] == "LTXVAudioVAEDecode"
    separated = _input(graph, audio, "samples")
    assert graph[str(separated[0])]["class_type"] == "LTXVSeparateAVLatent" and separated[1] == 1  # pyright: ignore[reportIndexIssue]


# --- RAM ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "source", "need"),
    [
        ("Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", "unet_gguf", 26.0),
        ("Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf", "unet_gguf", 32.0),
        ("Wan2.2-I2V-A14B-HighNoise-Q8_0.gguf", "unet_gguf", 38.0),
        ("wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models", 40.0),
    ],
)
def test_ram_need_follows_the_file_type_and_gguf_quality(name: str, source: ComfyVideoModelSource, need: float) -> None:
    assert min_free_ram_gb("wan22-i2v", source, name) == need


class _Run:
    """One executor run against the fake ComfyUI. ``ram`` answers free-RAM reads in order (last repeats)."""

    def __init__(self, client, tmp_path: Path, test_state, ram: list[float], released: bool = True) -> None:
        self.fake = FakeComfyUIClient()
        self.fake.runs = [
            ComfyRun(state="succeeded", videos=(ComfyOutputImage("OSM_video_00001.mp4", "OSM", "output"),))
        ]
        self.ram = list(ram)
        self.events: list[str] = []
        self.released_ok = released
        self.output = tmp_path / "out.mp4"
        self.spec = _body(_image_asset(client, tmp_path))

        def free_ram() -> float:
            value = self.ram.pop(0) if len(self.ram) > 1 else self.ram[0]
            self.events.append(f"ram:{value:g}")
            return value

        def release(when: str) -> bool:
            self.events.append(f"release:{when}")
            return self.released_ok

        self.executor = ComfyVideoExecutor(
            test_state._store,  # pyright: ignore[reportPrivateUsage]
            client=lambda: self.fake,
            base_url=lambda: "http://comfy.test",
            pick_seed=lambda seed: 7 if seed is None else seed,
            free_ram_gb=free_ram,
            release_comfyui=release,
        )

    def execute(self, session: FakeJobSession) -> None:
        record = GenerationRecord(
            id="vid-1",
            feature="comfy-video",
            contract_version=1,
            status="running",
            spec=self.spec,  # pyright: ignore[reportArgumentType]
            created_at=0,
            queued_at=0,
            attempt_count=1,
            outputs=(),
        )
        allocation = OutputAllocation(plan=VIDEO_OUTPUT_PLAN, asset_id="out", dest_path=str(self.output))
        self.executor.execute(record, (allocation,), session)


class _EndSession(FakeJobSession):
    """Records when the job ends its slot, in the run's event list."""

    def __init__(self, events: list[str]) -> None:
        super().__init__("vid-1")
        self._events = events

    def complete(self, result: str | list[str] | None) -> None:
        self._events.append("complete")

    def fail(self, error: str) -> None:
        self._events.append("fail")


def test_short_ram_frees_comfyui_first_and_then_runs(client, test_state, tmp_path: Path) -> None:
    run = _Run(client, tmp_path, test_state, ram=[10.0, 30.0])
    run.execute(_EndSession(run.events))
    assert run.events[:3] == ["ram:10", "release:need_room", "ram:30"]
    assert run.output.read_bytes() == b"comfy image"


def test_short_ram_that_freeing_cannot_fix_refuses_before_comfyui_gets_the_job(client, test_state, tmp_path: Path) -> None:
    run = _Run(client, tmp_path, test_state, ram=[10.0], released=False)
    with pytest.raises(CapabilityFailedError) as caught:
        run.execute(FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert "submit" not in run.fake.calls


def test_ram_running_out_during_a_clip_cancels_it_in_comfyui(client, test_state, tmp_path: Path) -> None:
    run = _Run(client, tmp_path, test_state, ram=[30.0, 3.0])
    run.fake.runs = [ComfyRun(state="running")]
    with pytest.raises(CapabilityFailedError) as caught:
        run.execute(FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert run.fake.cancelled == ["prompt-1"]


def test_comfyui_is_released_before_the_job_ends_its_slot(client, test_state, tmp_path: Path) -> None:
    run = _Run(client, tmp_path, test_state, ram=[30.0])
    run.execute(_EndSession(run.events))
    assert run.events[-2:] == ["release:after_job", "complete"]


def test_a_failed_release_does_not_fail_a_finished_clip(client, test_state, tmp_path: Path) -> None:
    run = _Run(client, tmp_path, test_state, ram=[30.0])

    def broken(when: str) -> bool:
        from services.comfyui.comfyui_client import ComfyUIError

        raise ComfyUIError("ComfyUI did not come back")

    run.executor._release_comfyui = broken  # pyright: ignore[reportPrivateUsage]
    session = _EndSession(run.events)
    run.execute(session)
    assert run.events[-1] == "complete"


class _CancelAfterSubmit(_EndSession):
    def __init__(self, fake: FakeComfyUIClient, events: list[str]) -> None:
        super().__init__(events)
        self._fake = fake

    def raise_if_cancelled(self) -> None:
        return None

    def wait_cancelled(self, timeout: float) -> bool:
        return "submit" in self._fake.calls


def test_cancel_in_osm_cancels_the_clip_in_comfyui(client, test_state, tmp_path: Path) -> None:
    run = _Run(client, tmp_path, test_state, ram=[30.0])
    run.fake.runs = [ComfyRun(state="running")]
    with pytest.raises(GenerationCancelledError):
        run.execute(_CancelAfterSubmit(run.fake, run.events))
    assert run.fake.cancelled == ["prompt-1"]
    # A cancelled clip also frees ComfyUI before it ends its slot.
    assert run.events[-2:] == ["release:after_job", "fail"]


def test_the_mp4_videohelpersuite_saves_under_gifs_is_found() -> None:
    entry = {
        "status": {"status_str": "success", "completed": True},
        "outputs": {"9": {"gifs": [{"filename": "OSM_video_00001.mp4", "subfolder": "OSM", "type": "output"}]}},
    }
    assert run_from_history(entry) == ComfyRun(
        state="succeeded", videos=(ComfyOutputImage("OSM_video_00001.mp4", "OSM", "output"),)
    )


# --- Releasing ComfyUI (Settings) --------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "freed_by_addon", "restarted"),
    [("keep", False, False), ("free", True, False), ("restart", False, True)],
)
def test_release_after_a_job_follows_the_setting(
    test_state, fake_services, mode: str, freed_by_addon: bool, restarted: bool
) -> None:
    settings = test_state.state.app_settings
    settings.comfyui_release = mode
    settings.comfyui_restart_script = r"E:\scripts\comfy-service.ps1"
    test_state._release_comfyui("after_job")  # pyright: ignore[reportPrivateUsage]
    assert ("free_models" in fake_services.comfyui_client.calls) is freed_by_addon
    assert bool(fake_services.comfyui_restarter.restarts) is restarted


def test_free_now_restarts_comfyui_when_the_addon_is_missing(client, test_state, fake_services) -> None:
    test_state.state.app_settings.comfyui_restart_script = r"E:\scripts\comfy-service.ps1"
    fake_services.comfyui_client.free_models_installed = False
    body = client.post("/api/video-studio/free-comfyui").json()
    assert body["freed"] is True
    assert fake_services.comfyui_restarter.restarts == [(r"E:\scripts\comfy-service.ps1", "http://127.0.0.1:8188")]



# OSM: measured 2026-12-17 (Q5 used 19.2 GB, Q6 22.8 GB) plus a 4 GB margin.
@pytest.mark.parametrize(
    ("name", "need"),
    [("ltx-2.5-22b-distilled-Q5_K_M.gguf", 23.0), ("ltx-2.5-22b-distilled-uncensored-v1.1-Q6_K.gguf", 27.0)],
)
def test_ltx_gguf_ram_need_covers_what_it_used(name: str, need: float) -> None:
    """Bug: the estimate is below what the build used, so a job starts and runs the PC out of RAM."""
    assert min_free_ram_gb("ltx25-msr", "unet_gguf", name) >= need


# --- OSM: the background slot of LTX multi-subject reference -----------------------------------


def _msr_body(references: tuple[str, ...], background: str | None, **params: object) -> dict[str, object]:
    body = _body(references=references, **{"model": LTX, "family": "ltx25-msr", "source": "diffusion_models", **params})
    body["inputs"]["background"] = {"assetId": background} if background else None  # pyright: ignore[reportIndexIssue]
    return body


def _slot_images(graph: Graph) -> dict[str, object]:
    guide = _nodes(graph, MSR_NODE)[0]
    inputs = graph[guide]["inputs"]  # pyright: ignore[reportIndexIssue]
    return {slot: _input(graph, _upstream(graph, guide, slot), "image")
            for slot in ("pic1", "pic2", "pic3", "pic4", "background") if slot in inputs}


def test_the_chosen_background_goes_to_the_background_slot_not_a_subject_slot() -> None:
    """Bug: the background lands in the next free subject slot (pic2) instead of the background slot."""
    graph = plan_video(_msr(), start_frame=None, references=["osm/girl.png"], seed=3, loras=[MSR_LORA],
                       background="osm/room.png").graph
    assert _slot_images(graph) == {"pic1": "osm/girl.png", "background": "osm/room.png"}


def test_a_background_keeps_the_subjects_in_slots_1_and_2_in_order() -> None:
    """Bug: choosing a background shifts or reorders the subjects."""
    graph = plan_video(_msr(), start_frame=None, references=["osm/a.png", "osm/b.png"], seed=3, loras=[MSR_LORA],
                       background="osm/room.png").graph
    assert _slot_images(graph) == {"pic1": "osm/a.png", "pic2": "osm/b.png", "background": "osm/room.png"}


def test_a_background_and_5_subjects_is_refused(client, tmp_path: Path) -> None:
    """Bug: 5 subjects plus a background is queued, though only 4 subject slots exist."""
    refs = tuple(_image_asset(client, tmp_path, f"s{i}.png") for i in range(5))
    room = _image_asset(client, tmp_path, "room.png")
    response = client.post(_CREATE, json=_msr_body(refs, room))
    assert response.status_code == 422
    assert "at most 4 reference images besides the background" in response.text
    with pytest.raises(CapabilityFailedError):
        plan_video(_msr(), start_frame=None, references=[f"osm/{i}.png" for i in range(5)], seed=3, loras=[MSR_LORA],
                   background="osm/room.png")


def test_a_background_on_h3_is_refused_not_ignored(client, tmp_path: Path) -> None:
    """Bug: a background sent with H3 (no background slot) is silently dropped."""
    face, room = _image_asset(client, tmp_path, "face.png"), _image_asset(client, tmp_path, "room.png")
    body = _msr_body((face,), room, model="MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf", family="h3", source="unet_gguf")
    response = client.post(_CREATE, json=body)
    assert response.status_code == 422
    assert "has no background slot" in response.text


def test_a_background_without_a_subject_is_refused(client, tmp_path: Path) -> None:
    """Bug: a background alone is queued, but the model needs at least one subject (pic1)."""
    response = client.post(_CREATE, json=_msr_body((), _image_asset(client, tmp_path, "room.png")))
    assert response.status_code == 422
    assert "needs at least one reference image" in response.text


def test_the_background_image_is_uploaded_and_wired_to_the_background_slot(client, test_state, tmp_path: Path) -> None:
    """Bug: the background is lost between the request and the run (never uploaded to ComfyUI)."""
    run = _Run(client, tmp_path, test_state, ram=[60.0])
    run.fake.folders = {"loras": (MSR_LORA,)}
    girl, room = _image_asset(client, tmp_path, "girl.png"), _image_asset(client, tmp_path, "room.png")
    run.spec = _msr_body((girl,), room)
    run.execute(_EndSession(run.events))
    girl_upload, room_upload = (f"osm/{Path(p).name}" for p in run.fake.uploaded)
    graph = run.fake.submitted[0]
    assert _slot_images(graph) == {"pic1": girl_upload, "background": room_upload}  # pyright: ignore[reportArgumentType]


def test_without_a_background_the_5th_reference_still_fills_the_background_slot() -> None:
    """Bug (regression): with no background chosen, the 5th reference no longer reaches the background slot."""
    names = [f"osm/{n}.png" for n in ("a", "b", "c", "d", "e")]
    graph = plan_video(_msr(), start_frame=None, references=names, seed=3, loras=[MSR_LORA]).graph
    assert _slot_images(graph) == dict(zip(("pic1", "pic2", "pic3", "pic4", "background"), names))


def test_only_ltx_multi_subject_reference_reports_a_background_slot(client) -> None:
    """Bug: the catalog says H3 or Wan have a background slot, so the page offers the toggle there."""
    families = client.get("/api/video-studio/catalog").json()["families"]
    assert {f["family"] for f in families if f["backgroundSlot"]} == {"ltx25-msr"}


# --- OSM: sound levelling and voices ------------------------------------------------------------


def test_clips_without_sound_are_not_levelled_and_clips_with_sound_are(client, test_state, tmp_path: Path, monkeypatch) -> None:
    """Bug: levelling runs on Wan clips, which have no sound (or skips the families that have it)."""
    import services.features.video.comfy_video as comfy_video

    levelled: list[str] = []
    monkeypatch.setattr(comfy_video, "level_clip_audio", lambda path: levelled.append(path) or True)
    wan = _Run(client, tmp_path, test_state, ram=[60.0])
    wan.execute(_EndSession(wan.events))
    assert levelled == []
    msr = _Run(client, tmp_path, test_state, ram=[60.0])
    msr.fake.folders = {"loras": (MSR_LORA,)}
    msr.spec = _msr_body((_image_asset(client, tmp_path, "girl.png"),), None)
    msr.execute(_EndSession(msr.events))
    assert levelled == [str(msr.output)]


def _audio_asset(client, tmp_path: Path, name: str = "voice.wav") -> str:
    from tests.test_http import _wav

    response = client.post("/api/assets", json={"path": str(_wav(tmp_path / name, duration_seconds=5.0))})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _voiced_body(references: tuple[str, ...], voices: list[tuple[int, str]], **params: object) -> dict[str, object]:
    body = _msr_body(references, None, **params)
    body["inputs"]["voices"] = [{"subject": n, "assetId": a} for n, a in voices]  # pyright: ignore[reportIndexIssue]
    return body


def _voice_plan(references: list[str], voices: dict[int, str]):
    return plan_video(_msr(), start_frame=None, references=references, seed=3, loras=[MSR_LORA], voices=voices).graph


def _voice_slots(graph: Graph) -> dict[str, str]:
    """Each guide voice input -> the audio file it loads, checked to go through the LTX audio VAE encoder."""
    guide = _nodes(graph, MSR_NODE)[0]
    inputs = graph[guide]["inputs"]  # pyright: ignore[reportIndexIssue]
    found: dict[str, str] = {}
    for slot in ("audio_ref1", "audio_ref2"):
        if slot not in inputs:
            continue
        encoder = _upstream(graph, guide, slot)
        assert graph[encoder]["class_type"] == "LTXVAudioVAEEncode"
        vae = _upstream(graph, encoder, "audio_vae")
        assert graph[vae]["class_type"] == "VAELoader" and _input(graph, vae, "vae_name") == LTX_AUDIO_VAE
        found[slot] = _input(graph, _upstream(graph, encoder, "audio"), "audio")  # pyright: ignore[reportArgumentType]
    return found


def test_subject_1s_voice_reaches_audio_ref1_through_the_audio_vae() -> None:
    """Bug: subject 1's voice never reaches the guide's audio_ref1, or skips the audio VAE encoder."""
    assert _voice_slots(_voice_plan(["osm/a.png"], {1: "osm/a.wav"})) == {"audio_ref1": "osm/a.wav"}


def test_subject_2s_voice_goes_to_audio_ref2_when_subject_1_has_none() -> None:
    """Bug: subject 2's voice lands in subject 1's slot."""
    assert _voice_slots(_voice_plan(["osm/a.png", "osm/b.png"], {2: "osm/b.wav"})) == {"audio_ref2": "osm/b.wav"}


def test_a_voice_for_a_subject_without_a_reference_image_is_refused(client, tmp_path: Path) -> None:
    """Bug: a voice for subject 2 is queued with only one reference image (the model needs pic2)."""
    face, voice = _image_asset(client, tmp_path, "face.png"), _audio_asset(client, tmp_path)
    response = client.post(_CREATE, json=_voiced_body((face,), [(2, voice)]))
    assert response.status_code == 422
    assert "has no reference image" in response.text
    with pytest.raises(CapabilityFailedError):
        _voice_plan(["osm/a.png"], {2: "osm/b.wav"})


def test_a_voice_for_subject_3_is_refused(client, tmp_path: Path) -> None:
    """Bug: a voice for subject 3 is accepted, though the model has only 2 voice slots."""
    faces = tuple(_image_asset(client, tmp_path, f"f{i}.png") for i in range(3))
    response = client.post(_CREATE, json=_voiced_body(faces, [(3, _audio_asset(client, tmp_path))]))
    assert response.status_code == 422
    assert "only for subjects 1 to 2" in response.text


def test_two_voices_for_one_subject_are_refused(client, tmp_path: Path) -> None:
    """Bug: two voices for the same subject are accepted (one silently wins)."""
    face = _image_asset(client, tmp_path, "face.png")
    a, b = _audio_asset(client, tmp_path, "a.wav"), _audio_asset(client, tmp_path, "b.wav")
    response = client.post(_CREATE, json=_voiced_body((face,), [(1, a), (1, b)]))
    assert response.status_code == 422
    assert "more than one voice" in response.text


def test_a_voice_on_wan_is_refused_not_ignored() -> None:
    """Bug: a voice sent with Wan (no voice slots) is silently dropped."""
    with pytest.raises(CapabilityFailedError, match="takes no voices"):
        plan_video(_params(), start_frame="osm/f.png", references=[], seed=3, loras=WAN22_LORAS, voices={1: "osm/a.wav"})


def test_an_image_is_refused_as_a_voice(client, tmp_path: Path) -> None:
    """Bug: an image (not audio) is accepted as a voice."""
    face, other = _image_asset(client, tmp_path, "face.png"), _image_asset(client, tmp_path, "other.png")
    response = client.post(_CREATE, json=_voiced_body((face,), [(1, other)]))
    assert response.status_code == 422


def test_the_voice_file_is_uploaded_and_wired_to_its_slot(client, test_state, tmp_path: Path) -> None:
    """Bug: the voice is lost between the request and the run (never uploaded to ComfyUI)."""
    run = _Run(client, tmp_path, test_state, ram=[60.0])
    run.fake.folders = {"loras": (MSR_LORA,)}
    run.spec = _voiced_body((_image_asset(client, tmp_path, "girl.png"),), [(1, _audio_asset(client, tmp_path))])
    run.execute(_EndSession(run.events))
    uploads = [f"osm/{Path(p).name}" for p in run.fake.uploaded]
    voice = next(name for name in uploads if name.endswith(".wav"))
    assert _voice_slots(run.fake.submitted[0]) == {"audio_ref1": voice}  # pyright: ignore[reportArgumentType]


def test_a_clip_without_voices_has_no_voice_inputs() -> None:
    """Bug (regression): voice inputs or audio loaders appear in a clip that has no voices."""
    graph = _voice_plan(["osm/a.png", "osm/b.png"], {})
    assert _voice_slots(graph) == {}
    assert _nodes(graph, "LoadAudio") == [] and _nodes(graph, "LTXVAudioVAEEncode") == []


def test_the_catalog_reports_3_voice_slots_for_h3_and_none_for_wan(client) -> None:
    """Bug: the catalog misses H3's 3 voice slots, or the change gives Wan voices or LTX more than 2."""
    families = client.get("/api/video-studio/catalog").json()["families"]
    assert {f["family"]: f["voiceSlots"] for f in families if f["voiceSlots"]} == {"ltx25-msr": 2, "h3": 3}


# --- OSM: H3 up to 15 s ---------------------------------------------------------------------------

H3_GGUF = "MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf"


def _h3_body(client, tmp_path: Path, seconds: float) -> dict[str, object]:
    face = _image_asset(client, tmp_path, f"face{seconds}.png")
    return _body(references=(face,), model=H3_GGUF, family="h3", source="unet_gguf", width=544, height=960,
                 durationSeconds=seconds)


def test_a_15_second_h3_clip_gets_362_frames() -> None:
    """Bug: a 15 s H3 clip is still cut to 7.3 s, or misses H3's 5+17k frame grid."""
    assert frame_count("h3", 15.0) == 362


def test_a_16_second_h3_clip_is_refused_not_cut_short(client, tmp_path: Path) -> None:
    """Bug: a 16 s H3 clip is quietly cut to the maximum instead of refused."""
    body = _h3_body(client, tmp_path, 15.0)
    body["params"]["durationSeconds"] = 16.0  # pyright: ignore[reportIndexIssue]
    response = client.post(_CREATE, json=body)
    assert response.status_code == 422
    assert "at most 15 seconds" in response.text or "less than or equal to 15" in response.text


def test_ltx_multi_subject_reference_still_stops_at_10_seconds(client, tmp_path: Path) -> None:
    """Bug: raising the API limit lets LTX multi-subject reference run 15 s."""
    face = _image_asset(client, tmp_path, "face.png")
    body = _body(references=(face,), model=LTX, family="ltx25-msr", source="diffusion_models", durationSeconds=15.0)
    response = client.post(_CREATE, json=body)
    assert response.status_code == 422
    assert "at most 10 seconds" in response.text


@pytest.mark.parametrize(("family", "model", "seconds", "limit"), [
    ("wan22-i2v", "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", 8.0, "7.5"),
    ("wan22-ti2v", "wan2.2_ti2v_5B_fp16.safetensors", 6.0, "5"),
])
def test_wan_models_keep_their_own_limits(client, tmp_path: Path, family: str, model: str, seconds: float, limit: str) -> None:
    """Bug: the Wan models lose their own maximum length after the change."""
    start = _image_asset(client, tmp_path, "start.png")
    source = "unet_gguf" if model.endswith(".gguf") else "diffusion_models"
    response = client.post(_CREATE, json=_body(start, model=model, family=family, source=source, durationSeconds=seconds))
    assert response.status_code == 422
    assert f"at most {limit} seconds" in response.text


def test_the_catalog_reports_15_seconds_for_h3(client) -> None:
    """Bug: the model list still says H3 stops at 7.3 s, so the page and assistant cap it there."""
    families = {f["family"]: f for f in client.get("/api/video-studio/catalog").json()["families"]}
    assert families["h3"]["maxSeconds"] == 15.0


def test_a_long_h3_clip_needs_more_free_ram_and_is_refused_where_a_short_one_starts(client, test_state, tmp_path: Path) -> None:
    """Bug: the RAM check ignores length, so a 15 s clip starts on a 5 s budget and runs out at the floor."""
    assert min_free_ram_gb("h3", "unet_gguf", H3_GGUF, 15.0) > min_free_ram_gb("h3", "unet_gguf", H3_GGUF, 5.2) + 4
    short = _Run(client, tmp_path, test_state, ram=[24.0], released=False)
    short.fake.folders = {"loras": ("minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors",)}
    short.spec = _h3_body(client, tmp_path, 5.2)
    short.execute(_EndSession(short.events))
    assert "submit" in short.fake.calls
    long = _Run(client, tmp_path, test_state, ram=[24.0], released=False)
    long.fake.folders = {"loras": ("minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors",)}
    long.spec = _h3_body(client, tmp_path, 15.0)
    with pytest.raises(CapabilityFailedError) as caught:
        long.execute(FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert "submit" not in long.fake.calls


def test_the_catalog_ram_figure_matches_what_a_default_length_job_checks(client, fake_services) -> None:
    """Bug: the RAM shown in the model list differs from what a default-length job is checked against."""
    fake = fake_services.comfyui_client
    fake.folders = {"unet_gguf": (H3_GGUF,), "loras": ("minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors",)}
    models = {m["name"]: m for m in client.get("/api/video-studio/catalog").json()["models"]}
    assert models[H3_GGUF]["minFreeRamGb"] == min_free_ram_gb("h3", "unet_gguf", H3_GGUF, 5.2)


# --- H3 voices ---------------------------------------------------------------------------------

_H3_NODE = "MiniMaxH3ReferenceToVideo"
_H3_LORA = "minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"


def _h3_voice_plan(references: list[str], voices: dict[int, str], prompt: str = "Victor scolds Mei", start: str | None = None):
    params = _params(prompt=prompt, model=H3_GGUF, family="h3", width=544, height=960)
    return plan_video(params, start_frame=start, references=references, seed=3, loras=[_H3_LORA], voices=voices).graph


def _h3_voices(graph: Graph) -> dict[str, str]:
    """Each H3 ref_audios input -> the audio file it loads."""
    node = _nodes(graph, _H3_NODE)[0]
    inputs = graph[node]["inputs"]  # pyright: ignore[reportIndexIssue]
    found: dict[str, str] = {}
    for slot in sorted(k for k in inputs if k.startswith("ref_audios.")):
        loader = _upstream(graph, node, slot)
        assert graph[loader]["class_type"] == "LoadAudio"
        found[slot] = _input(graph, loader, "audio")  # pyright: ignore[reportArgumentType]
    return found


def _h3_text(graph: Graph) -> str:
    text = _input(graph, _nodes(graph, _H3_NODE)[0], "prompt")
    assert isinstance(text, str)
    return text


def _section(text: str, name: str) -> str:
    return text.split(f"{name}:\n", 1)[1].split("\n\n", 1)[0]


def test_an_h3_subjects_voice_reaches_the_h3_voice_input() -> None:
    """Bug: a voice given to an H3 subject never reaches the H3 node's ref_audios."""
    assert _h3_voices(_h3_voice_plan(["osm/v.png"], {1: "osm/v.wav"})) == {"ref_audios.ref_audio_0": "osm/v.wav"}


def test_h3_voices_are_numbered_in_order_when_a_subject_is_skipped() -> None:
    """Bug: with voices for subjects 1 and 3, <Audio 2> is not tied to Subject 3 (or <Audio 3> appears)."""
    graph = _h3_voice_plan(["osm/a.png", "osm/b.png", "osm/c.png"], {3: "osm/c.wav", 1: "osm/a.wav"})
    assert _h3_voices(graph) == {"ref_audios.ref_audio_0": "osm/a.wav", "ref_audios.ref_audio_1": "osm/c.wav"}
    text = _h3_text(graph)
    assert "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)." in text
    assert "<Audio 2> is the voice-timbre reference for <Subject 3> (S3)." in text
    assert "<Audio 3>" not in text and "<Subject 2> (S2)" not in text


def test_an_osm_built_h3_prompt_declares_voices_as_references_not_copies() -> None:
    """Bug: the built prompt doesn't declare the voices, or marks them copied (H3 repeats the sample's words)."""
    text = _h3_text(_h3_voice_plan(["osm/a.png", "osm/b.png"], {1: "osm/a.wav", 2: "osm/b.wav"}))
    assert "<Audio 2> is the voice-timbre reference for <Subject 2> (S2)." in _section(text, "subject_definitions")
    retention = _section(text, "retention_analysis")
    assert "<Audio 1>: reference" in retention and "<Audio 2>: reference" in retention
    assert "copy -" not in text


_OWN = ("subject_definitions:\n<Subject 1> is Victor from <Picture 1>.\n\nsummary:\n[reference generation] He speaks.\n\n"
        "retention_analysis:\n<Subject 1>: fully_preserved\n\ndetailed_description:\n[Shot 1] He speaks.")


def test_a_hand_written_h3_prompt_gets_the_voice_lines_once() -> None:
    """Bug: a hand-written H3 prompt gets no voice lines, or one that declares them gets them twice."""
    text = _h3_text(_h3_voice_plan(["osm/v.png"], {1: "osm/v.wav"}, prompt=_OWN))
    assert "<Audio 1> is the voice-timbre reference for <Subject 1> (S1)." in _section(text, "subject_definitions")
    assert "<Audio 1>: reference" in _section(text, "retention_analysis")
    assert text.count("<Audio 1> is the voice-timbre") == 1
    declared = _OWN.replace("from <Picture 1>.", "from <Picture 1>.\n<Audio 1> is Victor's voice (S1).")
    assert _h3_text(_h3_voice_plan(["osm/v.png"], {1: "osm/v.wav"}, prompt=declared)) == declared


def test_a_voice_for_the_h3_start_frame_is_refused(client, tmp_path: Path) -> None:
    """Bug: a voice for subject 2 is accepted when the second picture is the start frame, not a reference."""
    with pytest.raises(CapabilityFailedError):
        _h3_voice_plan(["osm/v.png"], {2: "osm/f.wav"}, start="osm/frame.png")
    body = _h3_body(client, tmp_path, 5.0)
    body["inputs"]["startFrame"] = {"assetId": _image_asset(client, tmp_path, "start.png")}  # pyright: ignore[reportIndexIssue]
    body["inputs"]["voices"] = [{"subject": 2, "assetId": _audio_asset(client, tmp_path)}]  # pyright: ignore[reportIndexIssue]
    response = client.post(_CREATE, json=body)
    assert response.status_code == 422
    assert "has no reference image" in response.text


def test_an_h3_clip_without_voices_is_unchanged() -> None:
    """Bug (regression): an H3 clip without voices gets voice inputs, or its prompt is rewritten."""
    graph = _h3_voice_plan(["osm/a.png", "osm/b.png"], {}, prompt=_OWN)
    assert _h3_voices(graph) == {} and _nodes(graph, "LoadAudio") == []
    assert _h3_text(graph) == _OWN


def test_an_h3_voice_file_is_uploaded_and_wired(client, test_state, tmp_path: Path) -> None:
    """Bug: the H3 voice is never uploaded to ComfyUI, so the job runs without it."""
    run = _Run(client, tmp_path, test_state, ram=[60.0])
    run.fake.folders = {"unet_gguf": (H3_GGUF,), "loras": (_H3_LORA,)}
    body = _h3_body(client, tmp_path, 5.0)
    body["inputs"]["voices"] = [{"subject": 1, "assetId": _audio_asset(client, tmp_path)}]  # pyright: ignore[reportIndexIssue]
    run.spec = body
    run.execute(_EndSession(run.events))
    voice = next(f"osm/{Path(p).name}" for p in run.fake.uploaded if p.endswith(".wav"))
    assert _h3_voices(run.fake.submitted[0]) == {"ref_audios.ref_audio_0": voice}  # pyright: ignore[reportArgumentType]


# --- Reusing the model ComfyUI still holds -----------------------------------------------------

_WAN_Q4 = "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"


def _wan_need() -> float:
    return min_free_ram_gb("wan22-i2v", "unet_gguf", _WAN_Q4, 5.0)


def _first_clip_kept(client, test_state, tmp_path: Path) -> _Run:
    """One clip that ComfyUI keeps loaded: 60 GB free before it, 24 GB free after (the model is held)."""
    run = _Run(client, tmp_path, test_state, ram=[60.0, 24.0], released=False)
    run.execute(_EndSession(run.events))
    return run


def _second(run: _Run, ram: list[float], released: bool = False, session: FakeJobSession | None = None) -> None:
    run.ram, run.released_ok = list(ram), released
    run.events.clear()
    run.fake.calls.clear()
    run.execute(session or _EndSession(run.events))


def test_a_second_clip_on_the_kept_model_starts_below_the_full_need(client, test_state, tmp_path: Path) -> None:
    """Bug: a clip on the model ComfyUI still holds is refused for want of RAM the model already uses."""
    run = _first_clip_kept(client, test_state, tmp_path)
    assert 24.0 < _wan_need()
    _second(run, [24.0])
    assert "submit" in run.fake.calls and "complete" in run.events


def test_reusing_the_kept_model_does_not_free_comfyui_first(client, test_state, tmp_path: Path) -> None:
    """Bug: OSM frees ComfyUI before the clip, throwing away the model it was about to reuse."""
    run = _first_clip_kept(client, test_state, tmp_path)
    _second(run, [24.0])
    assert "release:need_room" not in run.events


def test_a_different_model_from_the_kept_one_needs_the_full_amount(client, test_state, tmp_path: Path) -> None:
    """Bug: any kept model lets the next clip skip the full RAM check, even on another model."""
    run = _first_clip_kept(client, test_state, tmp_path)
    run.spec["params"]["model"] = "Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf"  # pyright: ignore[reportIndexIssue]
    with pytest.raises(CapabilityFailedError) as caught:
        _second(run, [24.0], session=FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert "release:need_room" in run.events and "submit" not in run.fake.calls


def test_a_model_freed_after_its_clip_is_not_treated_as_loaded(client, test_state, tmp_path: Path) -> None:
    """Bug: the reuse shortcut applies after ComfyUI freed the model (Settings) or the clip failed."""
    freed = _Run(client, tmp_path, test_state, ram=[60.0, 24.0], released=True)
    freed.execute(_EndSession(freed.events))
    with pytest.raises(CapabilityFailedError):
        _second(freed, [24.0], released=False, session=FakeJobSession())
    failed = _Run(client, tmp_path, test_state, ram=[60.0, 24.0], released=False)
    failed.fake.runs = [ComfyRun(state="failed", error="boom")]
    with pytest.raises(CapabilityFailedError):
        failed.execute(FakeJobSession())
    failed.fake.runs = [ComfyRun(state="succeeded", videos=(ComfyOutputImage("OSM_video_00001.mp4", "OSM", "output"),))]
    with pytest.raises(CapabilityFailedError) as caught:
        _second(failed, [24.0], session=FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY


def test_reuse_falls_back_to_the_full_check_when_free_ram_has_dropped(client, test_state, tmp_path: Path) -> None:
    """Bug: something else took RAM since the last clip (it no longer holds just our model), yet reuse applies."""
    run = _first_clip_kept(client, test_state, tmp_path)
    with pytest.raises(CapabilityFailedError) as caught:
        _second(run, [18.0], session=FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert "submit" not in run.fake.calls


def test_reuse_below_the_running_room_is_refused(client, test_state, tmp_path: Path) -> None:
    """Bug: a reused model starts with free RAM below the floor plus the running margin."""
    run = _Run(client, tmp_path, test_state, ram=[60.0, 9.0], released=False)
    run.execute(_EndSession(run.events))
    assert 9.0 < RAM_FLOOR_GB + REUSE_MARGIN_GB
    with pytest.raises(CapabilityFailedError) as caught:
        _second(run, [9.0], session=FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert "submit" not in run.fake.calls


def test_after_freeing_comfyui_the_clip_waits_for_the_ram_to_come_back(client, test_state, tmp_path: Path) -> None:
    """Bug: OSM re-reads RAM once, straight after freeing, and refuses before Windows returns it."""
    run = _Run(client, tmp_path, test_state, ram=[10.0, 12.0, 20.0, 60.0])
    run.execute(_EndSession(run.events))
    assert run.events[:5] == ["ram:10", "release:need_room", "ram:12", "ram:20", "ram:60"]
    assert "submit" in run.fake.calls


def test_ram_that_never_comes_back_is_refused_after_a_bounded_wait(client, test_state, tmp_path: Path) -> None:
    """Bug: when freeing ComfyUI does not bring the RAM back, OSM waits forever."""
    run = _Run(client, tmp_path, test_state, ram=[10.0])
    with pytest.raises(CapabilityFailedError) as caught:
        run.execute(FakeJobSession())
    assert caught.value.code == COMFYUI_LOW_MEMORY
    assert run.events.count("ram:10") == ROOM_WAIT_TRIES + 2  # the check, the first re-read, then each wait


class _CancelWhileWaiting(FakeJobSession):
    def wait_cancelled(self, timeout: float) -> bool:
        self.cancelled = True
        return True


def test_cancelling_while_waiting_for_ram_stops_the_job(client, test_state, tmp_path: Path) -> None:
    """Bug: a cancel during the wait for RAM is ignored, and the clip starts or keeps waiting."""
    run = _Run(client, tmp_path, test_state, ram=[10.0])
    with pytest.raises(GenerationCancelledError):
        run.execute(_CancelWhileWaiting())
    assert "submit" not in run.fake.calls
    assert run.events.count("ram:10") == 2


# --- H3 fast steps -----------------------------------------------------------------------------


def _h3_steps(**fields: object) -> object:
    params = _params(prompt="Mari smiles", model=H3_GGUF, family="h3", width=544, height=960, **fields)
    graph = plan_video(params, start_frame=None, references=["osm/mari.png"], seed=3, loras=[_H3_LORA]).graph
    return _input(graph, _nodes(graph, "BasicScheduler")[0], "steps")


def test_an_h3_clip_runs_4_steps_by_default() -> None:
    """Bug: an H3 clip with no step count still runs 6 steps."""
    assert _h3_steps() == 4


def test_the_catalog_says_4_fast_steps_for_h3(client) -> None:
    """Bug: the Videos page and the assistant are told 6 steps while the graph runs 4 (or the reverse)."""
    families = {f["family"]: f for f in client.get("/api/video-studio/catalog").json()["families"]}
    assert families["h3"]["fastSteps"] == 4 == _h3_steps()


def test_a_hand_set_h3_step_count_still_wins() -> None:
    """Bug: the new default overrides a step count set by hand."""
    assert _h3_steps(steps=6) == 6


def test_other_models_keep_their_step_counts(client) -> None:
    """Bug: the change lands on another model's row and alters its steps."""
    families = {f["family"]: (f["steps"], f["fastSteps"]) for f in client.get("/api/video-studio/catalog").json()["families"]}
    del families["h3"]
    assert families == {
        "wan22-i2v": (20, 4), "wan22-t2v": (20, 4), "wan22-ti2v": (20, 4), "wan21-i2v": (20, 4),
        "wan21-t2v": (25, 4), "ltx25-msr": (8, 8),
    }
