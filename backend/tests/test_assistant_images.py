"""OSM: the assistant's image tools. OSM's own Z-Image Turbo and every ComfyUI image family."""

from __future__ import annotations

import pytest

from services.sqlite_store import SqliteStore
from handlers.image_studio_handler import IMAGE_LORAS_DIRNAME
from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    call, finish_job, ingest, last_generation, request_body, saved_history, say, setup_agent, tool_return,
)
from tests.test_http import _png, _wav

KLEIN = "flux-2-klein-4b.safetensors"
QWEN = "qwen_image_edit_2511.safetensors"
SDXL = "juggernautXL_v9.safetensors"
SD15 = "dreamshaper_8.safetensors"
ZIMAGE_GGUF = "z_image_turbo-Q8_0.gguf"
OSM_MODEL = "osm-z-image-turbo"


@pytest.fixture
def comfy(fake_services):
    fake = fake_services.comfyui_client
    fake.folders = {
        "diffusion_models": (KLEIN, QWEN, "wan2.2_t2v_high_noise_14B_fp8.safetensors"),
        "unet_gguf": (ZIMAGE_GGUF,),
        "checkpoints": (SDXL, SD15),
        "loras": ("klein_style.safetensors", "wan_motion_lora.safetensors"),
        "text_encoders": ("qwen_3_4b.safetensors", "qwen_3_8b_fp8.safetensors"),
        "clip_gguf": (),
    }
    return fake


@pytest.fixture
def osm_z_image(test_state, create_fake_model_files):
    create_fake_model_files(include_zit=True)
    lora = test_state.config.default_models_dir / IMAGE_LORAS_DIRNAME / "osm_style.safetensors"
    lora.parent.mkdir(parents=True, exist_ok=True)
    lora.write_bytes(b"x")
    return lora


def image_call(params, job_number=1, reference_asset_ids=None):
    args = {"params": {"prompt": "A lighthouse on a cliff at dusk", **params}, "job_number": job_number}
    if reference_asset_ids is not None:
        args["reference_asset_ids"] = reference_asset_ids
    return call("generate_image", args)


def run(client, provider, *responses, text="Make an image of a lighthouse"):
    provider.responses.extend([*responses, say("Done.")])
    body = request_body(text)
    response = client.post("/api/assistant/turn", json=body)
    assert response.status_code == 200, response.text
    return body, response


def catalog(client, provider, test_state):
    body, _ = run(client, provider, call("list_image_models"), text="Which image models do I have?")
    return tool_return(test_state, body["request_id"], "list_image_models")


def by_model(listing):
    return {entry["model"]: entry for entry in listing["models"]}


def nothing_queued(test_state):
    return not SqliteStore(test_state.config.app_data_dir).has_queued()


# 1
def test_the_list_offers_every_comfyui_image_family_with_its_reference_rule(client, test_state, setup_agent, comfy, osm_z_image):
    provider, _ = setup_agent
    models = by_model(catalog(client, provider, test_state))
    assert {name: (entry["family"], entry["reference_images"]) for name, entry in models.items()} == {
        OSM_MODEL: ("z-image", "none"),
        KLEIN: ("flux2-klein", "optional"),
        QWEN: ("qwen-image-edit", "required"),
        SDXL: ("sdxl", "none"),
        SD15: ("sd15", "none"),
        ZIMAGE_GGUF: ("z-image", "none"),
    }
    assert (models[SDXL]["steps"], models[KLEIN]["steps"]) == (30, 4)


# 2
def test_each_engine_offers_its_own_image_loras_and_no_video_loras(client, test_state, setup_agent, comfy, osm_z_image):
    provider, _ = setup_agent
    listing = catalog(client, provider, test_state)
    assert listing["osm_loras"] == ["osm_style.safetensors"]
    assert listing["comfyui_loras"] == ["klein_style.safetensors"]
    models = by_model(listing)
    assert models[OSM_MODEL]["lora_list"] == "osm_loras"
    assert models[KLEIN]["lora_list"] == "comfyui_loras"


# 3
def test_with_comfyui_off_the_list_still_offers_osm_z_image_and_says_why(client, test_state, setup_agent, comfy, osm_z_image):
    provider, _ = setup_agent
    comfy.unreachable = "ComfyUI is not running at http://127.0.0.1:8188."
    listing = catalog(client, provider, test_state)
    assert list(by_model(listing)) == [OSM_MODEL]
    assert listing["comfyui_error"] == "ComfyUI is not running at http://127.0.0.1:8188."


# 4
def test_osm_z_image_without_its_model_is_listed_as_unavailable_with_the_reason(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    entry = by_model(catalog(client, provider, test_state))[OSM_MODEL]
    assert entry["available"] is False
    assert entry["unavailable_reason"] == "Download the Z-Image Turbo model."


# 5
def test_osm_z_image_queues_text_to_image_with_its_loras_and_seed(client, test_state, setup_agent, comfy, osm_z_image):
    provider, _ = setup_agent
    _, response = run(client, provider, image_call({
        "model": OSM_MODEL, "width": 832, "height": 1216, "seed": 42,
        "loras": [{"name": "osm_style.safetensors", "strength": 0.7}],
    }))
    generation = last_generation(response, client)
    assert generation["feature"] == "text-to-image"
    params = generation["spec"]["params"]
    assert (params["provider"], params["width"], params["height"], params["seed"]) == ("local", 832, 1216, 42)
    assert params["loras"] == [{"name": "osm_style.safetensors", "strength": 0.7}]


# 6
@pytest.mark.parametrize(("model", "family", "source", "steps", "cfg", "size"), [
    (SDXL, "sdxl", "checkpoints", 30, 6.0, (832, 1216)),
    (KLEIN, "flux2-klein", "diffusion_models", 4, 1.0, (768, 1344)),
    (ZIMAGE_GGUF, "z-image", "unet_gguf", 8, 1.0, (1024, 1024)),
])
def test_a_comfyui_model_queues_with_its_family_loader_and_defaults(client, setup_agent, comfy, model, family, source, steps, cfg, size):
    provider, _ = setup_agent
    _, response = run(client, provider, image_call({"model": model}))
    generation = last_generation(response, client)
    assert generation["feature"] == "comfy-image"
    params = generation["spec"]["params"]
    assert (params["family"], params["source"], params["steps"], params["cfg"]) == (family, source, steps, cfg)
    assert (params["width"], params["height"]) == size


# 7
def test_named_settings_override_the_model_defaults(client, setup_agent, comfy):
    provider, _ = setup_agent
    _, response = run(client, provider, image_call({
        "model": SDXL, "steps": 12, "cfg": 3.5, "width": 1024, "height": 640, "negative_prompt": "blurry, text",
    }))
    params = last_generation(response, client)["spec"]["params"]
    assert (params["steps"], params["cfg"], params["width"], params["height"]) == (12, 3.5, 1024, 640)
    assert params["negativePrompt"] == "blurry, text"


# 8
def test_a_model_that_is_not_installed_is_sent_back_with_the_real_names(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    body, _ = run(client, provider, image_call({"model": "flux-2-dev.safetensors"}))
    assert nothing_queued(test_state)
    history = saved_history(test_state, body["request_id"])
    assert "flux-2-dev.safetensors is not an installed image model" in history
    assert KLEIN in history


# 9
@pytest.mark.parametrize(("model", "lora"), [
    (KLEIN, "klein_styel.safetensors"),
    (KLEIN, "osm_style.safetensors"),
    (OSM_MODEL, "klein_style.safetensors"),
])
def test_a_lora_outside_that_models_list_is_refused(client, test_state, setup_agent, comfy, osm_z_image, model, lora):
    provider, _ = setup_agent
    body, _ = run(client, provider, image_call({"model": model, "loras": [{"name": lora}]}))
    assert nothing_queued(test_state)
    assert f"LoRA {lora} is not available for this model" in saved_history(test_state, body["request_id"])


# 10
def test_a_listed_text_encoder_is_used_and_an_unlisted_one_is_refused(client, test_state, setup_agent, comfy):
    provider, _ = setup_agent
    _, response = run(client, provider, image_call({"model": KLEIN, "text_encoder": "qwen_3_8b_fp8.safetensors"}))
    assert last_generation(response, client)["spec"]["params"]["textEncoder"] == "qwen_3_8b_fp8.safetensors"
    body, response = run(client, provider, image_call({"model": KLEIN, "text_encoder": "t5xxl.safetensors"}))
    assert last_generation(response, client) is None
    assert "Text encoder t5xxl.safetensors is not available" in saved_history(test_state, body["request_id"])


# 11
def test_klein_gets_the_reference_images(client, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    faces = [ingest(client, _png(tmp_path / f"face{index}.png"))["id"] for index in range(2)]
    _, response = run(client, provider, image_call({"model": KLEIN}, reference_asset_ids=faces))
    assert last_generation(response, client)["spec"]["inputs"]["references"] == [{"assetId": asset_id} for asset_id in faces]


# 12
@pytest.mark.parametrize(("model", "with_reference", "message"), [
    (QWEN, False, "needs the image to edit"),
    (SDXL, True, "takes no reference images"),
    (SD15, True, "takes no reference images"),
    (ZIMAGE_GGUF, True, "takes no reference images"),
    (OSM_MODEL, True, "takes no reference images"),
])
def test_the_reference_rule_is_enforced_not_ignored(client, test_state, tmp_path, setup_agent, comfy, osm_z_image, model, with_reference, message):
    provider, _ = setup_agent
    refs = [ingest(client, _png(tmp_path / "ref.png"))["id"]] if with_reference else None
    body, _ = run(client, provider, image_call({"model": model}, reference_asset_ids=refs))
    assert nothing_queued(test_state)
    assert message in saved_history(test_state, body["request_id"])


# 13
def test_a_video_or_deleted_reference_gets_a_clear_message(client, test_state, tmp_path, setup_agent, comfy):
    provider, _ = setup_agent
    audio = ingest(client, _wav(tmp_path / "sound.wav"))["id"]
    gone = ingest(client, _png(tmp_path / "gone.png"))["id"]
    assert client.delete(f"/api/assets/{gone}").status_code in (200, 204)
    for asset_id, message in ((audio, "must be an image"), (gone, "was deleted")):
        body, response = run(client, provider, image_call({"model": KLEIN}, reference_asset_ids=[asset_id]))
        assert response.status_code == 200
        assert nothing_queued(test_state)
        assert message in saved_history(test_state, body["request_id"])


# 14
def test_too_many_references_or_loras_get_a_plain_limit_message(client, test_state, tmp_path, setup_agent, comfy, osm_z_image):
    provider, _ = setup_agent
    refs = [ingest(client, _png(tmp_path / f"r{index}.png"))["id"] for index in range(4)]
    body, _ = run(client, provider, image_call({"model": KLEIN}, reference_asset_ids=refs))
    assert "At most 3 reference images" in saved_history(test_state, body["request_id"])
    loras = [{"name": "osm_style.safetensors"}] * 5
    body, _ = run(client, provider, image_call({"model": OSM_MODEL, "loras": loras}))
    assert "At most 4 LoRAs" in saved_history(test_state, body["request_id"])
    assert nothing_queued(test_state)


# 15
def test_image_and_video_jobs_share_one_job_number_sequence_and_cap(client, test_state, setup_agent, comfy):
    provider, args = setup_agent
    _, response = run(client, provider, image_call({"model": KLEIN}, job_number=1),
                      call("generate_video", {"params": args, "job_number": 2}))
    ids = response.json()["generation_ids"]
    assert len(set(ids)) == 2
    body, _ = run(client, provider, image_call({"model": KLEIN}, job_number=99))
    assert "Do not queue more" in saved_history(test_state, body["request_id"])


# 16
def test_a_finished_image_reports_its_size_and_no_clip_length(client, test_state, setup_agent, osm_z_image):
    provider, _ = setup_agent
    body, response = run(client, provider, image_call({"model": OSM_MODEL, "width": 768, "height": 512}))
    generation = last_generation(response, client)
    # Queued before the job ends: a finished job can resume the run on its own before the test does.
    provider.responses.extend([call("get_generation_status", {"generation_id": generation["id"]}), say("It is done.")])
    finish_job(test_state, generation["id"])
    assert client.post(f"/api/assistant/runs/{body['request_id']}/continue").status_code == 200
    result = tool_return(test_state, body["request_id"], "get_generation_status")
    assert result["status"] == "succeeded"
    assert result["clip_seconds"] is None
    # The fake Z-Image pipeline draws 32x32 whatever is asked: the size must come from the file.
    assert result["size"] == "32x32"


# 17
def test_an_image_does_not_change_the_settings_the_next_video_carries_over(client, test_state, setup_agent, osm_z_image):
    provider, args = setup_agent
    conversation = request_body()["conversation_id"]
    for text, response in (("A tall wave", call("generate_video", {**args, "aspectRatio": "9:16"})),
                           ("Now a square image", image_call({"model": OSM_MODEL, "width": 1024, "height": 1024}))):
        provider.responses.extend([response, say("Queued.")])
        body = {**request_body(text), "conversation_id": conversation}
        job = last_generation(client.post("/api/assistant/turn", json=body), client)
        finish_job(test_state, job["id"])
        client.post(f"/api/assistant/runs/{body['request_id']}/continue")
    provider.responses.append(say("Which settings?"))
    follow_up = {**request_body("Another video"), "conversation_id": conversation}
    assert client.post("/api/assistant/turn", json=follow_up).status_code == 200
    assert '"aspectRatio":"9:16"' in provider.instructions[-1]


# 18
def test_the_instructions_name_both_image_tools(client, setup_agent):
    provider, _ = setup_agent
    run(client, provider)
    assert "list_image_models" in provider.instructions[-1]
    assert "generate_image" in provider.instructions[-1]



# OSM 9
def test_flux3_klein_and_qwen_image_21_are_listed_and_take_references(client, test_state, tmp_path, setup_agent, comfy):
    """Bug: the assistant does not offer them, or refuses references on Qwen Image 2.1 as on SDXL."""
    provider, _ = setup_agent
    flux3, qwen21 = "flux3_image_klein_sd_int8_convrot.safetensors", "qwen-image-2.1-step90000-Q8_0.gguf"
    comfy.folders = {**comfy.folders, "diffusion_models": (*comfy.folders["diffusion_models"], flux3),
                     "unet_gguf": (*comfy.folders["unet_gguf"], qwen21)}
    models = by_model(catalog(client, provider, test_state))
    assert (models[flux3]["family"], models[flux3]["reference_images"]) == ("flux3-klein", "optional")
    assert (models[qwen21]["family"], models[qwen21]["reference_images"]) == ("qwen-image-21", "optional")

    face = ingest(client, _png(tmp_path / "face.png"))["id"]
    _, response = run(client, provider, image_call({"model": qwen21}, reference_asset_ids=[face]))
    spec = last_generation(response, client)["spec"]
    assert spec["params"]["family"] == "qwen-image-21"
    assert spec["inputs"]["references"] == [{"assetId": face}]



# OSM fast 7
def test_the_assistant_uses_qwen_image_21_fast_mode_and_the_list_says_it_is_there(client, test_state, setup_agent, comfy):
    """Bug: the assistant runs Qwen Image 2.1 at 35 steps when its Turbo LoRA is installed, or does not list fast mode."""
    provider, _ = setup_agent
    qwen21 = "qwen-image-2.1-step90000-Q8_0.gguf"
    comfy.folders = {**comfy.folders, "unet_gguf": (*comfy.folders["unet_gguf"], qwen21),
                     "loras": (*comfy.folders["loras"], "chatrlabs-omni-turbo-8step-fp32.safetensors")}
    models = by_model(catalog(client, provider, test_state))
    assert (models[qwen21]["fast_available"], models[qwen21]["fast_steps"]) == (True, 8)
    assert models[KLEIN]["fast_available"] is False

    _, response = run(client, provider, image_call({"model": qwen21}))
    assert last_generation(response, client)["spec"]["params"]["fast"] is True
