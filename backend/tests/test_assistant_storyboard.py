"""OSM: the assistant's storyboard tools, run against a fake app window."""

from __future__ import annotations

import copy
import json
import ntpath
import time

import pytest

from _routes._errors import HTTPError
from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    call, ingest, request_body, saved_history, say, setup_agent, tool_return,
)
from tests.test_http import _mp4, _png

PROJECT = "project-1"
OTHER = "project-2"
LIMITS = "/api/assistant/limits"


class FakeWindow:
    """The app window's side of the editor bridge: two projects; the first has two scenes."""

    connected = True

    def __init__(self, test_state=None, generation_id="scene-job"):
        self.calls: list[tuple[str, dict]] = []
        self.assets: list[dict] = []
        self.scenes = {"scene-1": {"title": "Arrival", "prompt": "Old prompt", "dialog": "Hi."}, "scene-2": {"title": "Exit"}}
        self.projects = {PROJECT: (self.scenes, self.assets), OTHER: ({"other-1": {"title": "Elsewhere"}}, [])}
        self.episodes: list[dict] = []
        self.generation_id = generation_id
        self.test_state = test_state
        self.activity_during: dict[str, str] = {}

    async def call(self, op, args, *, timeout=None):
        self.calls.append((op, copy.deepcopy(dict(args))))
        if self.test_state is not None:
            progress = list(self.test_state.assistant._progress.values())
            self.activity_during[op] = progress[-1].activity if progress else ""
        scenes, assets = self.projects.get(args.get("project_id"), self.projects[PROJECT])
        if args.get("scene_id") not in (None, *scenes):
            raise HTTPError(400, f"No scene '{args['scene_id']}' in this project.", code="EDITOR_COMMAND_FAILED")
        if op == "list_projects":
            return {"projects": [{"id": PROJECT, "name": "Salt"}, {"id": OTHER, "name": "Neon"}]}
        if op == "get_project":
            return {"id": args["project_id"], "assets": copy.deepcopy(assets), "timelines": [{"id": "t", "clips": []}],
                    "scenes": [{"id": key, **value, "current_video": None} for key, value in scenes.items()]}
        if op == "storyboard_snapshot":
            return {"snapshot": {"scenes": copy.deepcopy(scenes), "ingredients": [], "assets": copy.deepcopy(assets),
                                 "episodes": copy.deepcopy(self.episodes)}}
        if op == "restore_storyboard":
            scenes.clear()
            scenes.update(copy.deepcopy(args["snapshot"]["scenes"]))
            self.episodes[:] = copy.deepcopy(args["snapshot"].get("episodes", []))
            return {"restored": True}
        if op == "add_episode":
            self.episodes.append({"id": f"episode-{len(self.episodes) + 1}", "title": args.get("title") or f"Episode {len(self.episodes) + 1}"})
            return {"episode_id": self.episodes[-1]["id"]}
        if op == "add_media":
            added = [{"id": f"asset-{len(assets) + i}", "type": "video", "path": "C:/projects/p/" + ntpath.basename(path)}
                     for i, path in enumerate(args["paths"])]
            assets.extend(added)
            return {"assets": added}
        if op == "update_scene":
            scenes[args["scene_id"]].update({k: v for k, v in args.items() if k not in ("project_id", "scene_id")})
            return {"scene_id": args["scene_id"]}
        if op == "delete_scene":
            del scenes[args["scene_id"]]
            return {"deleted_scene_id": args["scene_id"]}
        if op == "add_ingredient":
            return {"ingredient_id": "ingredient-1", "images": 1}
        if op == "set_scene_start_frame":
            return {"start_frame_ingredient_id": args["ingredient_id"]}
        if op == "generate_scene":
            return {"scene_id": args["scene_id"], "generation_id": self.generation_id}
        return {"ok": True}

    def ops(self, op):
        return [args for name, args in self.calls if name == op]

    def writes(self):
        return [name for name, _ in self.calls if name not in ("get_project", "storyboard_snapshot", "list_projects")]


@pytest.fixture
def window(test_state):
    fake = FakeWindow(test_state)
    test_state.editor_bridge = fake
    return fake


def turn(client, provider, *responses, text="Put my new videos in the storyboard"):
    provider.responses.extend([*responses, say("Done.")])
    body = request_body(text)
    response = client.post("/api/assistant/turn", json=body)
    assert response.status_code == 200, response.text
    return body, response


def retries(test_state, run_id) -> str:
    return json.dumps([part for message in json.loads(saved_history(test_state, run_id))
                       for part in message.get("parts", []) if part.get("part_kind") == "retry-prompt"])


# 1
def test_putting_a_video_in_a_scene_that_has_one_adds_a_version(client, test_state, tmp_path, setup_agent, window):
    """Bug: the new video replaces the scene's video, or the editor refuses because one is already there."""
    provider, _ = setup_agent
    video = ingest(client, _mp4(tmp_path / "take2.mp4", duration_seconds=2))
    window.scenes["scene-1"]["asset_id"] = "earlier-video"
    turn(client, provider, call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-1", "asset_id": video["id"]}))
    [update] = window.ops("update_scene")
    assert update["append_asset_version"] is True
    assert update["asset_id"] == window.assets[0]["id"]


# 2
def test_a_video_put_in_two_scenes_is_imported_once(client, test_state, tmp_path, setup_agent, window):
    """Bug: each put copies the file into the project again, so the project fills with duplicates."""
    provider, _ = setup_agent
    video = ingest(client, _mp4(tmp_path / "shared.mp4", duration_seconds=2))
    turn(client, provider,
         call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-1", "asset_id": video["id"]}),
         call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-2", "asset_id": video["id"]}))
    assert len(window.ops("add_media")) == 1
    assert {args["asset_id"] for args in window.ops("update_scene")} == {window.assets[0]["id"]}


# 3
@pytest.mark.parametrize("which", ["image", "missing", "deleted"])
def test_putting_a_non_video_in_a_scene_changes_nothing(client, test_state, tmp_path, setup_agent, window, which):
    """Bug: an image, a wrong ID or a deleted video reaches the editor and changes the project."""
    provider, _ = setup_agent
    if which == "image":
        asset_id = ingest(client, _png(tmp_path / "still.png"))["id"]
    elif which == "missing":
        asset_id = "no-such-asset"
    else:
        asset_id = ingest(client, _mp4(tmp_path / "gone.mp4", duration_seconds=2))["id"]
        assert client.delete(f"/api/assets/{asset_id}").status_code in (200, 204)
    body, _ = turn(client, provider, call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-1", "asset_id": asset_id}))
    assert window.writes() == []
    assert asset_id in retries(test_state, body["request_id"])


# 4
def test_a_start_frame_must_be_an_image(client, test_state, tmp_path, setup_agent, window):
    """Bug: a video is accepted as a start frame and the scene cannot generate."""
    provider, _ = setup_agent
    video = ingest(client, _mp4(tmp_path / "clip.mp4", duration_seconds=2))
    image = ingest(client, _png(tmp_path / "frame.png"))
    body, _ = turn(client, provider,
                   call("set_scene_start_frame", {"project_id": PROJECT, "scene_id": "scene-1", "image_asset_id": video["id"]}),
                   call("set_scene_start_frame", {"project_id": PROJECT, "scene_id": "scene-1", "image_asset_id": image["id"]}))
    assert "must be an image" in retries(test_state, body["request_id"])
    [ingredient] = window.ops("add_ingredient")
    assert ntpath.basename(ingredient["image_paths"][0]) == ntpath.basename(image["path"])
    assert window.ops("set_scene_start_frame") == [{"project_id": PROJECT, "scene_id": "scene-1", "ingredient_id": "ingredient-1"}]


# 5
def test_a_closed_window_is_reported_to_the_model_without_hanging(client, test_state, setup_agent):
    """Bug: the tool waits for a window that is not there, or the turn fails with a 503."""
    provider, _ = setup_agent
    started = time.monotonic()
    body, _ = turn(client, provider, call("list_projects"))
    assert time.monotonic() - started < 10
    assert "not open" in tool_return(test_state, body["request_id"], "list_projects")["error"]


# 6
def test_an_editor_refusal_goes_back_to_the_model_as_a_retry(client, test_state, setup_agent, window):
    """Bug: a wrong scene ID crashes the turn instead of letting the model fix it."""
    provider, _ = setup_agent
    body, response = turn(client, provider,
                          call("update_scene", {"project_id": PROJECT, "scene_id": "scene-9", "title": "X"}),
                          call("update_scene", {"project_id": PROJECT, "scene_id": "scene-1", "title": "X"}))
    assert "No scene 'scene-9'" in retries(test_state, body["request_id"])
    assert window.scenes["scene-1"]["title"] == "X"


# 7
def test_generate_scene_counts_toward_the_job_limit(client, test_state, setup_agent, window):
    """Bug: the assistant queues scene after scene past the job limit the user set."""
    provider, _ = setup_agent
    assert client.put(LIMITS, json={"jobs": 1}).status_code == 200
    job = client.post("/api/generations/text-to-video", json={"params": {
        "prompt": "A wave", "model": "ltx-2.5-fast", "resolution": "270p", "duration": 2, "fps": 24, "aspectRatio": "16:9"}}).json()
    window.generation_id = job["id"]
    body, _ = turn(client, provider,
                   call("generate_scene", {"project_id": PROJECT, "scene_id": "scene-1", "job_number": 1}),
                   call("generate_scene", {"project_id": PROJECT, "scene_id": "scene-2", "job_number": 2}))
    assert len(window.ops("generate_scene")) == 1
    assert "at most 1 jobs" in retries(test_state, body["request_id"])


# 8
def test_the_model_is_offered_the_storyboard_tools(client, setup_agent, window):
    """Bug: the tools exist but are never registered, so the model cannot see them."""
    provider, _ = setup_agent
    turn(client, provider)
    offered = set(provider.tools[-1])
    assert {"list_projects", "get_project", "put_in_scene", "set_scene_start_frame", "add_scene", "update_scene",
            "set_scene_version", "generate_scene", "storyboard_to_timeline", "delete_scene", "undo_storyboard_change",
            "place_clip", "delete_clips", "undo_timeline_edit"} <= offered


# 9
def test_update_scene_sends_only_the_named_fields(client, setup_agent, window):
    """Bug: unnamed fields go out empty and wipe the scene's prompt and dialog."""
    provider, _ = setup_agent
    turn(client, provider, call("update_scene", {"project_id": PROJECT, "scene_id": "scene-1", "title": "Landing"}))
    assert window.ops("update_scene") == [{"project_id": PROJECT, "scene_id": "scene-1", "title": "Landing"}]
    assert window.scenes["scene-1"]["prompt"] == "Old prompt"


# 10
def test_storyboard_tools_show_a_readable_progress_label(client, tmp_path, setup_agent, window):
    """Bug: the assistant window shows "Working" while the storyboard changes."""
    provider, _ = setup_agent
    video = ingest(client, _mp4(tmp_path / "label.mp4", duration_seconds=2))
    turn(client, provider, call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-1", "asset_id": video["id"]}),
         call("get_project", {"project_id": PROJECT}))
    assert window.activity_during["update_scene"] == "Adding to scene"
    assert window.activity_during["get_project"] == "Reading the storyboard"


def undo(project_id=PROJECT, **extra):
    return call("undo_storyboard_change", {"project_id": project_id, **extra})


def rename(title, scene_id="scene-1", project_id=PROJECT):
    return call("update_scene", {"project_id": project_id, "scene_id": scene_id, "title": title})


# 11 (new list 1)
def test_a_project_video_goes_into_a_scene_without_a_second_copy(client, setup_agent, window):
    """Bug: a video already in the project's Assets is refused, or copied into the project again."""
    provider, _ = setup_agent
    window.assets.append({"id": "proj-video", "type": "video", "path": "C:/projects/p/take.mp4"})
    turn(client, provider, call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-1", "asset_id": "proj-video"}))
    assert window.ops("add_media") == []
    assert [args["asset_id"] for args in window.ops("update_scene")] == ["proj-video"]


# 12 (new list 2)
def test_a_project_image_is_refused_by_put_in_scene(client, test_state, setup_agent, window):
    """Bug: a still from the project's Assets is attached as a scene version that cannot play."""
    provider, _ = setup_agent
    window.assets.append({"id": "proj-image", "type": "image", "path": "C:/projects/p/still.png"})
    body, _ = turn(client, provider, call("put_in_scene", {"project_id": PROJECT, "scene_id": "scene-1", "asset_id": "proj-image"}))
    assert window.writes() == []
    assert "must be a video" in retries(test_state, body["request_id"])


# 13 (new list 3)
def test_place_clip_imports_a_gen_space_asset_and_places_the_project_copy(client, tmp_path, setup_agent, window):
    """Bug: the Gen Space ID reaches the timeline, which only knows project assets, so nothing is placed."""
    provider, _ = setup_agent
    video = ingest(client, _mp4(tmp_path / "wide.mp4", duration_seconds=2))
    turn(client, provider, call("place_clip", {"project_id": PROJECT, "asset_id": video["id"], "start_time": 4}))
    [imported] = window.assets
    assert window.ops("place_clip") == [{"project_id": PROJECT, "asset_id": imported["id"], "start_time": 4}]


# 14 (new list 4)
def test_a_deleted_scene_comes_back_with_undo(client, setup_agent, window):
    """Bug: a scene the assistant deletes is gone for good."""
    provider, _ = setup_agent
    turn(client, provider, call("delete_scene", {"project_id": PROJECT, "scene_id": "scene-2"}))
    assert list(window.scenes) == ["scene-1"]
    turn(client, provider, undo())
    assert list(window.scenes) == ["scene-1", "scene-2"]


# 15 (new list 5)
def test_undo_goes_back_one_step_at_a_time_newest_first(client, setup_agent, window):
    """Bug: undo jumps straight to the oldest snapshot, or undoes the same step twice."""
    provider, _ = setup_agent
    turn(client, provider, rename("B"), rename("C"))
    turn(client, provider, undo())
    assert window.scenes["scene-1"]["title"] == "B"
    turn(client, provider, undo())
    assert window.scenes["scene-1"]["title"] == "Arrival"


# 16 (new list 6)
def test_undo_asks_first_when_the_storyboard_changed_since(client, test_state, setup_agent, window):
    """Bug: undo silently throws away edits the user made by hand after the assistant's change."""
    provider, _ = setup_agent
    turn(client, provider, rename("Assistant title"))
    window.scenes["scene-2"]["title"] = "Hand edit"
    body, _ = turn(client, provider, undo())
    assert "changed since" in tool_return(test_state, body["request_id"], "undo_storyboard_change")["error"]
    assert window.ops("restore_storyboard") == []
    turn(client, provider, undo(discard_later_changes=True))
    assert window.scenes["scene-1"]["title"] == "Arrival"


# 17 (new list 7)
def test_a_refused_change_leaves_no_undo_step(client, test_state, setup_agent, window):
    """Bug: a failed change records a step, so the next undo reverses an earlier, real change instead."""
    provider, _ = setup_agent
    turn(client, provider, rename("Kept"))
    turn(client, provider, rename("X", scene_id="scene-9"))
    turn(client, provider, undo())
    assert window.scenes["scene-1"]["title"] == "Arrival"
    body, _ = turn(client, provider, undo())
    assert "no assistant storyboard change" in tool_return(test_state, body["request_id"], "undo_storyboard_change")["error"]


# 18 (new list 8)
def test_undo_with_nothing_to_undo_changes_nothing(client, test_state, setup_agent, window):
    """Bug: undo with an empty history restores an empty storyboard or crashes the turn."""
    provider, _ = setup_agent
    body, _ = turn(client, provider, undo())
    assert "no assistant storyboard change" in tool_return(test_state, body["request_id"], "undo_storyboard_change")["error"]
    assert window.writes() == []


# 19 (new list 9)
def test_undo_steps_belong_to_their_project(client, test_state, setup_agent, window):
    """Bug: undo in one project restores another project's storyboard over it."""
    provider, _ = setup_agent
    turn(client, provider, rename("Changed in Salt"))
    body, _ = turn(client, provider, undo(OTHER))
    assert "no assistant storyboard change" in tool_return(test_state, body["request_id"], "undo_storyboard_change")["error"]
    assert window.projects[OTHER][0] == {"other-1": {"title": "Elsewhere"}}
    turn(client, provider, undo())
    assert window.scenes["scene-1"]["title"] == "Arrival"


# 20 (new list 10)
def test_get_project_lists_timelines_only_when_asked(client, test_state, setup_agent, window):
    """Bug: every storyboard read carries the whole timeline and fills the chat's context."""
    provider, _ = setup_agent
    body, _ = turn(client, provider, call("get_project", {"project_id": PROJECT}))
    assert "timelines" not in tool_return(test_state, body["request_id"], "get_project")
    body, _ = turn(client, provider, call("get_project", {"project_id": PROJECT, "include_timelines": True}))
    assert tool_return(test_state, body["request_id"], "get_project")["timelines"] == [{"id": "t", "clips": []}]


# 21 (new list 11)
def test_the_new_tools_show_readable_progress_labels(client, setup_agent, window):
    """Bug: deleting and undoing show "Working", so the user cannot tell what changed."""
    provider, _ = setup_agent
    window.assets.append({"id": "proj-video", "type": "video", "path": "C:/projects/p/take.mp4"})
    turn(client, provider, call("delete_scene", {"project_id": PROJECT, "scene_id": "scene-2"}), undo(),
         call("place_clip", {"project_id": PROJECT, "asset_id": "proj-video"}),
         call("delete_clips", {"project_id": PROJECT, "clip_ids": ["c1"]}),
         call("undo_timeline_edit", {"project_id": PROJECT}))
    assert {op: window.activity_during[op] for op in ("delete_scene", "restore_storyboard", "place_clip", "delete_clips", "undo")} == {
        "delete_scene": "Deleting a scene", "restore_storyboard": "Undoing a storyboard change",
        "place_clip": "Placing a clip", "delete_clips": "Deleting clips", "undo": "Undoing a timeline edit"}


# 22 (workspace list 9)
def test_the_open_project_reaches_the_instructions_only_when_one_is_open(client, setup_agent):
    """Bug: "fill this storyboard" makes the assistant guess the project, or a stale project leaks into other chats."""
    provider, _ = setup_agent
    provider.responses.extend([say("Done."), say("Done.")])
    body = request_body("Fill this storyboard")
    body["workspace"] = {"project_id": PROJECT, "project_name": "Salt & Neon", "tab": "storyboard"}
    assert client.post("/api/assistant/turn", json=body).status_code == 200
    assert f'"Salt & Neon" (project_id {PROJECT}) open on its Storyboard tab' in provider.instructions[-1]
    assert client.post("/api/assistant/turn", json=request_body("Hello")).status_code == 200
    assert "project_id" not in provider.instructions[-1]


# 23 (episodes list 11)
def test_update_scene_without_an_episode_leaves_the_scene_in_its_episode(client, setup_agent, window):
    """Bug: renaming a scene sends an empty episode and takes it out of its episode."""
    provider, _ = setup_agent
    turn(client, provider, rename("Landing"),
         call("update_scene", {"project_id": PROJECT, "scene_id": "scene-2", "episode_id": "none"}),
         call("update_scene", {"project_id": PROJECT, "scene_id": "scene-1", "episode_id": "episode-2"}))
    landing, out, moved = window.ops("update_scene")
    assert "episode_id" not in landing
    assert out["episode_id"] == ""
    assert moved["episode_id"] == "episode-2"


# 24 (episodes list 12)
def test_add_episode_and_an_episode_cut_send_their_commands_and_undo_removes_the_episode(client, setup_agent, window):
    """Bug: the episode cut includes the whole series, or an episode the assistant made cannot be undone."""
    provider, _ = setup_agent
    turn(client, provider, call("add_episode", {"project_id": PROJECT, "title": "Pilot"}),
         call("storyboard_to_timeline", {"project_id": PROJECT, "episode_id": "episode-1"}))
    assert window.episodes == [{"id": "episode-1", "title": "Pilot"}]
    assert window.ops("storyboard_to_timeline") == [{"project_id": PROJECT, "episode_id": "episode-1"}]
    turn(client, provider, undo())
    assert window.episodes == []
