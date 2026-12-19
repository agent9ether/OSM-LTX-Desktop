"""OSM: the assistant's ComfyUI video tools (MiniMax H3 and Wan, the Videos page's models)."""

from __future__ import annotations

import shutil
import time

import pytest

from services.comfyui.comfyui_client import ComfyOutputImage, ComfyRun
from services.sqlite_store import SqliteStore
from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    call, finish_job, ingest, last_generation, request_body, saved_history, say, setup_agent, tool_return,
)
from tests.test_http import _png, _wav
from tests.test_remote_generations import _mp4

H3 = "minimax_h3_ref2va_pruned_int8_convrot.safetensors"
H3_GGUF = "MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf"
WAN22_I2V = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
WAN21_T2V = "wan2.1_t2v_14B_fp8.safetensors"
TI2V = "wan2.2_ti2v_5B_fp16.safetensors"
STYLE = "wan_style_lora.safetensors"


@pytest.fixture
def comfy(fake_services, tmp_path):
    fake = fake_services.comfyui_client
    fake.folders = {
        "diffusion_models": (H3, WAN22_I2V, "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", WAN21_T2V, TI2V),
        "unet_gguf": (H3_GGUF,),
        "loras": ("h3_dmad_4step.safetensors", STYLE, "lightx2v_t2v_14b_cfg_step_distill_rank64.safetensors"),
    }
    clip = _mp4(tmp_path / "comfy-out.mp4", duration_seconds=2.0)
    fake.runs = [ComfyRun(state="succeeded", videos=(ComfyOutputImage("OSM_00001.mp4", "OSM", "output"),))]
    fake.download = lambda base_url, image, dest_path: shutil.copyfile(clip, dest_path)
    fake_services.gpu_info.available_ram_gb = 30
    return fake


def video_call(params, job_number=1, start=None, references=None):
    args: dict[str, object] = {"params": {"prompt": "A lighthouse keeper walks along the cliff at dusk", **params},
                               "job_number": job_number}
    if start is not None:
        args["start_frame_asset_id"] = start
    if references is not None:
        args["reference_asset_ids"] = references
    return call("generate_comfyui_video", args)


def run(client, provider, *responses, text="Make a clip of the lighthouse keeper"):
    provider.responses.extend([*responses, say("Done.")])
    body = request_body(text)
    response = client.post("/api/assistant/turn", json=body)
    assert response.status_code == 200, response.text
    return body, response


def catalog(client, provider, test_state):
    body, _ = run(client, provider, call("list_comfyui_video_models"), text="Which ComfyUI video models do I have?")
    return tool_return(test_state, body["request_id"], "list_comfyui_video_models")


def by_model(listing):
    return {entry["model"]: entry for entry in listing["models"]}


def nothing_queued(test_state):
    return not SqliteStore(test_state.config.app_data_dir).has_queued()


def image(client, tmp_path, name="face.png"):
    return ingest(client, _png(tmp_path / name))["id"]


# 1
def test_the_list_gives_each_family_its_start_frame_reference_and_sound_rules(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    models = by_model(catalog(client, provider, test_state))
    rules = {name: (entry["family"], entry["start_frame"], entry["reference_images"], entry["makes_sound"])
             for name, entry in models.items()}
    assert rules == {
        H3: ("h3", "optional", "required", True),
        H3_GGUF: ("h3", "optional", "required", True),
        WAN22_I2V: ("wan22-i2v", "required", "none", False),
        WAN21_T2V: ("wan21-t2v", "none", "none", False),
        TI2V: ("wan22-ti2v", "optional", "none", False),
    }


# 2
def test_the_list_gives_each_models_ram_need_and_the_ram_free_now(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    listing = catalog(client, provider, test_state)
    models = by_model(listing)
    assert listing["free_ram_gb"] == 30
    assert models[H3]["min_free_ram_gb"] == 40.0
    assert models[H3_GGUF]["min_free_ram_gb"] < models[H3]["min_free_ram_gb"]


# 3
def test_with_comfyui_off_the_list_says_why(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    comfy.unreachable = "ComfyUI is not running at http://127.0.0.1:8188."
    listing = catalog(client, provider, test_state)
    assert listing["models"] == []
    assert listing["comfyui_error"] == "ComfyUI is not running at http://127.0.0.1:8188."


# 4
def test_h3_without_its_speed_lora_is_unavailable_and_refused_before_queueing(client, test_state, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    comfy.folders["loras"] = (STYLE,)
    entry = by_model(catalog(client, provider, test_state))[H3]
    assert entry["available"] is False
    assert "4-step DMAD LoRA" in entry["unavailable_reason"]
    body, _ = run(client, provider, video_call({"model": H3}, references=[image(client, tmp_path)]))
    assert nothing_queued(test_state)
    assert "4-step DMAD LoRA" in saved_history(test_state, body["request_id"])


# 5
@pytest.mark.parametrize(("model", "family", "source", "size", "seconds", "needs"), [
    (H3, "h3", "diffusion_models", (544, 960), 5.2, "references"),
    (H3_GGUF, "h3", "unet_gguf", (544, 960), 5.2, "references"),
    (WAN21_T2V, "wan21-t2v", "diffusion_models", (832, 480), 5.0, None),
    (WAN22_I2V, "wan22-i2v", "diffusion_models", (832, 480), 5.0, "start"),
])
def test_a_model_queues_with_its_family_loader_and_defaults(client, tmp_path, setup_agent, comfy, model, family, source, size, seconds, needs):
    provider, _ = setup_agent
    face = image(client, tmp_path)
    _, response = run(client, provider, video_call(
        {"model": model}, start=face if needs == "start" else None, references=[face] if needs == "references" else None,
    ))
    generation = last_generation(response, client)
    assert generation["feature"] == "comfy-video"
    params = generation["spec"]["params"]
    assert (params["family"], params["source"]) == (family, source)
    assert (params["width"], params["height"], params["durationSeconds"]) == (*size, seconds)
    assert params["fast"] is True


# 6
def test_named_settings_override_the_model_defaults(client, setup_agent, comfy):
    provider, _ = setup_agent
    _, response = run(client, provider, video_call({
        "model": WAN21_T2V, "duration_seconds": 3.0, "width": 640, "height": 640, "steps": 12, "cfg": 4.5,
        "seed": 9, "fast": False,
    }))
    params = last_generation(response, client)["spec"]["params"]
    assert (params["durationSeconds"], params["width"], params["height"]) == (3.0, 640, 640)
    assert (params["steps"], params["cfg"], params["seed"], params["fast"]) == (12, 4.5, 9, False)


# 7
def test_a_clip_longer_than_the_family_allows_is_refused_with_the_maximum(client, test_state, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    """Bug: the assistant accepts a 16 s H3 clip instead of sending it back with the 15 s maximum."""
    body, _ = run(client, provider, video_call({"model": H3, "duration_seconds": 16.0}, references=[image(client, tmp_path)]))
    assert nothing_queued(test_state)
    assert "at most 15 seconds" in saved_history(test_state, body["request_id"])


def test_the_assistant_queues_a_15_second_h3_clip(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: the assistant refuses a 15 s H3 clip with the old 7.3 s limit."""
    provider, _ = setup_agent
    _, response = run(client, provider, video_call({"model": H3, "duration_seconds": 15.0}, references=[image(client, tmp_path)]))
    assert last_generation(response, client)["spec"]["params"]["durationSeconds"] == 15.0


# 8
def test_a_model_that_is_not_installed_is_sent_back_with_the_real_names(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    body, _ = run(client, provider, video_call({"model": "hunyuan_video_13b.safetensors"}))
    assert nothing_queued(test_state)
    history = saved_history(test_state, body["request_id"])
    assert "hunyuan_video_13b.safetensors is not an installed ComfyUI video model" in history
    assert WAN21_T2V in history


# 9
def test_loras_must_come_from_comfyuis_video_lora_list_and_stay_under_the_limit(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    body, _ = run(client, provider, video_call({"model": WAN21_T2V, "loras": [{"name": "klein_style.safetensors"}]}))
    assert "LoRA klein_style.safetensors is not available" in saved_history(test_state, body["request_id"])
    body, _ = run(client, provider, video_call({"model": WAN21_T2V, "loras": [{"name": STYLE}] * 5}))
    assert "At most 4 LoRAs" in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)
    _, response = run(client, provider, video_call({"model": WAN21_T2V, "loras": [{"name": STYLE, "strength": 0.6}]}))
    assert last_generation(response, client)["spec"]["params"]["loras"] == [{"name": STYLE, "strength": 0.6}]


# 10
@pytest.mark.parametrize(("model", "with_start", "message"), [
    (WAN22_I2V, False, "starts from an image"),
    (WAN21_T2V, True, "makes video from text only"),
])
def test_the_start_frame_rule_is_enforced_not_ignored(client, test_state, tmp_path, setup_agent, comfy, model, with_start, message):
    provider, _ = setup_agent
    start = image(client, tmp_path) if with_start else None
    body, _ = run(client, provider, video_call({"model": model}, start=start))
    assert nothing_queued(test_state)
    assert message in saved_history(test_state, body["request_id"])


# 11
def test_the_reference_rule_is_enforced_not_ignored(client, test_state, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    faces = [image(client, tmp_path, f"face{index}.png") for index in range(4)]
    for params, refs, message in (
        ({"model": H3}, None, "needs at least one reference image"),
        ({"model": WAN21_T2V}, faces[:1], "takes no reference images"),
        ({"model": H3}, faces, "At most 3 reference images"),
    ):
        body, _ = run(client, provider, video_call(params, references=refs))
        assert message in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)
    _, response = run(client, provider, video_call({"model": H3}, references=faces[:2]))
    assert last_generation(response, client)["spec"]["inputs"]["references"] == [{"assetId": face} for face in faces[:2]]


# 12
def test_a_video_audio_or_deleted_input_gets_a_clear_message(client, test_state, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    audio = ingest(client, _wav(tmp_path / "sound.wav"))["id"]
    clip = ingest(client, _mp4(tmp_path / "clip.mp4", duration_seconds=1.0))["id"]
    gone = image(client, tmp_path, "gone.png")
    assert client.delete(f"/api/assets/{gone}").status_code in (200, 204)
    for start, refs, message in (
        (clip, None, "must be an image"), (None, [audio], "must be an image"), (gone, None, "was deleted"),
    ):
        model = WAN22_I2V if start is not None else H3
        body, response = run(client, provider, video_call({"model": model}, start=start, references=refs))
        assert response.status_code == 200
        assert message in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)


# 13
def test_sound_for_wan_and_a_negative_prompt_for_h3_are_refused_not_dropped(client, test_state, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    body, _ = run(client, provider, video_call({"model": WAN21_T2V, "sound": "waves and gulls"}))
    assert "makes no sound" in saved_history(test_state, body["request_id"])
    body, _ = run(client, provider, video_call({"model": H3, "negative_prompt": "blurry"}, references=[image(client, tmp_path)]))
    assert "takes no negative prompt" in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)
    _, response = run(client, provider, video_call({"model": H3, "sound": "waves and gulls"}, references=[image(client, tmp_path, "f2.png")]))
    assert last_generation(response, client)["spec"]["params"]["soundPrompt"] == "waves and gulls"


# 14
def test_comfyui_video_jobs_share_the_job_number_sequence_and_cap(client, test_state, setup_agent, comfy):
    provider, args = setup_agent
    _, response = run(client, provider, video_call({"model": WAN21_T2V}, job_number=1),
                      call("generate_video", {"params": args, "job_number": 2}))
    assert len(set(response.json()["generation_ids"])) == 2
    body, _ = run(client, provider, video_call({"model": WAN21_T2V}, job_number=99))
    assert "Do not queue more" in saved_history(test_state, body["request_id"])


# 15
def test_a_finished_clip_reports_its_length_and_size_and_a_failed_one_its_reason(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    body, response = run(client, provider, video_call({"model": WAN21_T2V, "duration_seconds": 2.0}))
    generation = last_generation(response, client)
    # Queued before the job ends: a finished job can resume the run on its own before the test does.
    provider.responses.extend([call("get_generation_status", {"generation_id": generation["id"]}), say("Done.")])
    finish_job(test_state, generation["id"])
    client.post(f"/api/assistant/runs/{body['request_id']}/continue")
    result = tool_return(test_state, body["request_id"], "get_generation_status")
    assert (result["status"], result["clip_seconds"], result["size"]) == ("succeeded", 2.0, "16x16")

    comfy.runs = [ComfyRun(state="failed", error="out of memory")]
    body, response = run(client, provider, video_call({"model": WAN21_T2V}))
    failed = last_generation(response, client)
    # The app records ComfyUI's reason as the job fails (on_failure); the test executor has no hook.
    test_state.video_studio.record_failure(failed["id"], "Wan 2.1 needs about 36 GB of free RAM to start, and 20 GB is free.")
    provider.responses.extend([call("get_generation_status", {"generation_id": failed["id"]}), say("It failed.")])
    test_state.generation_queue.start()
    try:
        deadline = time.monotonic() + 5
        while test_state.queued_generations.get_generation(failed["id"]).status not in ("failed", "cancelled"):
            assert time.monotonic() < deadline
            time.sleep(0.02)
    finally:
        test_state.generation_queue.stop()
    client.post(f"/api/assistant/runs/{body['request_id']}/continue")
    result = tool_return(test_state, body["request_id"], "get_generation_status")
    assert result["status"] == "failed"
    assert result["failure"] == "Wan 2.1 needs about 36 GB of free RAM to start, and 20 GB is free."


# 16
def test_a_comfyui_clip_does_not_change_the_settings_the_next_ltx_clip_carries_over(client, test_state, setup_agent, comfy):
    provider, args = setup_agent
    conversation = request_body()["conversation_id"]
    for text, response in (("A tall wave", call("generate_video", {**args, "aspectRatio": "9:16"})),
                           ("Now a Wan clip", video_call({"model": WAN21_T2V}))):
        provider.responses.extend([response, say("Queued.")])
        body = {**request_body(text), "conversation_id": conversation}
        job = last_generation(client.post("/api/assistant/turn", json=body), client)
        finish_job(test_state, job["id"])
        assert test_state.queued_generations.get_generation(job["id"]).status == "succeeded"
        client.post(f"/api/assistant/runs/{body['request_id']}/continue")
    provider.responses.append(say("Which settings?"))
    follow_up = {**request_body("Another video"), "conversation_id": conversation}
    assert client.post("/api/assistant/turn", json=follow_up).status_code == 200
    assert '"aspectRatio":"9:16"' in provider.instructions[-1]


# 17
def test_the_instructions_name_both_comfyui_video_tools(client, setup_agent):
    provider, _ = setup_agent
    run(client, provider)
    instructions = provider.instructions[-1]
    assert "list_comfyui_video_models" in instructions and "generate_comfyui_video" in instructions
    assert "MiniMax H3" in instructions



# OSM 18
def test_msr_takes_5_references_and_is_not_queued_without_one(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: the assistant refuses 5 references on LTX multi-subject reference, or queues it with none."""
    provider, _ = setup_agent
    ltx = "ltx-2.5-22b-distilled-Q5_K_M.gguf"
    comfy.folders = {**comfy.folders, "unet_gguf": (*comfy.folders["unet_gguf"], ltx),
                     "loras": (*comfy.folders["loras"], "LTX-2.5-Licon-MSR-V2.safetensors")}
    comfy.nodes = {"ComfyUILTX25MSRMultiReferenceGuide"}
    refs = [image(client, tmp_path, f"face{i}.png") for i in range(5)]

    body, _ = run(client, provider, video_call({"model": ltx}), text="Make the clip")
    assert nothing_queued(test_state)
    assert "needs at least one reference image" in saved_history(test_state, body["request_id"])

    _, response = run(client, provider, video_call({"model": ltx}, job_number=2, references=refs))
    spec = last_generation(response, client)["spec"]
    assert spec["params"]["family"] == "ltx25-msr"
    assert spec["inputs"]["references"] == [{"assetId": asset_id} for asset_id in refs]


# --- OSM: background_asset_id for LTX multi-subject reference ---

LTX_MSR = "ltx-2.5-22b-distilled-Q5_K_M.gguf"


def _with_msr(comfy):
    comfy.folders = {**comfy.folders, "unet_gguf": (*comfy.folders["unet_gguf"], LTX_MSR),
                     "loras": (*comfy.folders["loras"], "LTX-2.5-Licon-MSR-V2.safetensors")}
    comfy.nodes = {"ComfyUILTX25MSRMultiReferenceGuide"}


def background_call(params, references, background, job_number=1):
    return call("generate_comfyui_video", {
        "params": {"prompt": "A lighthouse keeper walks along the cliff at dusk", **params}, "job_number": job_number,
        "reference_asset_ids": references, "background_asset_id": background,
    })


def test_the_assistant_passes_the_background_on_to_the_job(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: the tool drops background_asset_id, so the place goes nowhere."""
    provider, _ = setup_agent
    _with_msr(comfy)
    girl, room = image(client, tmp_path, "girl.png"), image(client, tmp_path, "room.png")
    _, response = run(client, provider, background_call({"model": LTX_MSR}, [girl], room))
    inputs = last_generation(response, client)["spec"]["inputs"]
    assert inputs["references"] == [{"assetId": girl}] and inputs["background"] == {"assetId": room}


def test_the_assistant_refuses_a_background_for_a_model_without_the_slot(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: a background for H3 is accepted (and dropped) instead of sent back."""
    provider, _ = setup_agent
    face, room = image(client, tmp_path, "face.png"), image(client, tmp_path, "room.png")
    body, _ = run(client, provider, background_call({"model": H3}, [face], room))
    assert "has no background slot" in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)


def test_the_assistant_refuses_a_background_that_is_not_an_image(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: a sound file is accepted as the background."""
    provider, _ = setup_agent
    _with_msr(comfy)
    face = image(client, tmp_path, "face.png")
    sound = ingest(client, _wav(tmp_path / "sound.wav"))["id"]
    body, _ = run(client, provider, background_call({"model": LTX_MSR}, [face], sound))
    assert "must be an image" in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)


# --- OSM: voices for LTX multi-subject reference ---


def voice_call(params, references, voices, job_number=1):
    return call("generate_comfyui_video", {
        "params": {"prompt": "A lighthouse keeper walks along the cliff at dusk", **params}, "job_number": job_number,
        "reference_asset_ids": references, "voices": voices,
    })


def test_the_assistant_passes_a_voice_on_to_the_job(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: the tool drops the voice, so the clip is made without it."""
    provider, _ = setup_agent
    _with_msr(comfy)
    face = image(client, tmp_path, "face.png")
    voice = ingest(client, _wav(tmp_path / "voice.wav"))["id"]
    _, response = run(client, provider, voice_call({"model": LTX_MSR}, [face], [{"subject": 1, "audio_asset_id": voice}]))
    assert last_generation(response, client)["spec"]["inputs"]["voices"] == [{"subject": 1, "assetId": voice}]


def test_the_assistant_refuses_a_voice_for_a_model_without_voice_slots(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: a voice for Wan text-to-video is accepted (and dropped) instead of sent back."""
    provider, _ = setup_agent
    voice = ingest(client, _wav(tmp_path / "voice.wav"))["id"]
    body, _ = run(client, provider, voice_call({"model": WAN21_T2V}, [], [{"subject": 1, "audio_asset_id": voice}]))
    assert "takes no voices" in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)


def test_the_assistant_passes_h3_voices_on_to_the_job(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: the tool refuses H3 voices ("takes no voices") or drops them before the job."""
    provider, _ = setup_agent
    faces = [image(client, tmp_path, f"face{i}.png") for i in range(3)]
    voice = ingest(client, _wav(tmp_path / "voice.wav"))["id"]
    _, response = run(client, provider, voice_call({"model": H3_GGUF}, faces, [{"subject": 3, "audio_asset_id": voice}]))
    assert last_generation(response, client)["spec"]["inputs"]["voices"] == [{"subject": 3, "assetId": voice}]

