"""OSM: steering. With "Keep chatting while videos generate" on, a message does not wait for the jobs
of the turn before it: a written reply frees the chat, and a new message ends a wait on jobs."""

from __future__ import annotations

import json
import time
from uuid import uuid4

import pytest

from state.app_settings import AppSettings
from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    _LMStudio, _loaded, _use_server, assistant_job_id, call, finish_job, saved_history, say, setup_agent,
)
from tests.test_assistant_queue import chat_url, enqueue, settled, wait_for

LIMITS = "/api/assistant/limits"
gemini = pytest.mark.parametrize("setup_agent", ["gemini"], indirect=True)
local = pytest.mark.parametrize("setup_agent", ["local"], indirect=True)


def first_job_then_second_message(client, test_state, provider, args, *, wait: bool, steer: bool = True):
    """A first message queues a job (the queue is stopped, so it stays queued), then a second message is queued."""
    test_state.state.app_settings.assistant_steer = steer
    conversation_id, first_id = str(uuid4()), str(uuid4())
    provider.responses.append(call("generate_video", {"params": args, "job_number": 1}))
    if wait:
        provider.responses.append(call("wait_for_generation", {"generation_id": assistant_job_id({"request_id": first_id}, 1)}))
    else:
        provider.responses.append(say("Queued."))
    provider.responses.append(say("Second done."))
    assert client.post(f"{chat_url(conversation_id)}/queue", json={"id": first_id, "text": "A wave"}).status_code == 200
    wait_for(client, conversation_id, lambda chat: chat["turns"] and chat["turns"][0]["response"])
    enqueue(client, conversation_id, "Meanwhile, write the next scene")
    return conversation_id, first_id, assistant_job_id({"request_id": first_id}, 1)


def assert_second_message_held(client, conversation_id):
    time.sleep(0.3)
    chat = client.get(chat_url(conversation_id)).json()
    assert len(chat["turns"]) == 1
    assert chat["turns"][0]["response"]["status"] == "waiting"
    assert [item["text"] for item in chat["queue"]] == ["Meanwhile, write the next scene"]


def both_done(client, conversation_id):
    return wait_for(client, conversation_id, lambda chat: len(chat["turns"]) == 2 and settled(chat))


# 1
@pytest.mark.parametrize("setup_agent", ["gemini"], indirect=True)
def test_with_steering_a_server_reply_frees_the_chat_while_its_job_runs(client, test_state, setup_agent):
    """Bug: with LM Studio the next message still waits for the videos to finish."""
    provider, args = setup_agent
    with _LMStudio([_loaded("org/qwen3-27b", 144384)]) as lm:
        _use_server(test_state, lm.url)
        conversation_id, _, _ = first_job_then_second_message(client, test_state, provider, args, wait=False)
        chat = both_done(client, conversation_id)
    assert [turn["response"]["text"] for turn in chat["turns"]] == ["Queued.", "Second done."]


# 2
@pytest.mark.parametrize("setup_agent", ["gemini"], indirect=True)
def test_without_steering_the_server_still_holds_the_chat(client, test_state, setup_agent):
    """Bug: the default changes, and messages start on top of running jobs for everyone."""
    provider, args = setup_agent
    with _LMStudio([_loaded("org/qwen3-27b", 144384)]) as lm:
        _use_server(test_state, lm.url)
        conversation_id, _, _ = first_job_then_second_message(client, test_state, provider, args, wait=False, steer=False)
        assert_second_message_held(client, conversation_id)


# 3
@gemini
def test_a_new_message_ends_a_wait_and_the_job_keeps_running(client, test_state, setup_agent):
    """Bug: a message sent while the assistant waits on a video sits in the queue until the video is done,
    or steering cancels the video."""
    provider, args = setup_agent
    conversation_id, _, job_id = first_job_then_second_message(client, test_state, provider, args, wait=True)
    chat = both_done(client, conversation_id)
    assert chat["turns"][0]["response"]["status"] == "complete"
    assert chat["turns"][1]["response"]["text"] == "Second done."
    assert test_state.queued_generations.get_generation(job_id).status == "queued"


# 4
@gemini
def test_the_ended_wait_is_answered_so_the_history_stays_valid(client, test_state, setup_agent):
    """Bug: the wait_for_generation call is left without a result, so the next turn's history is rejected."""
    provider, args = setup_agent
    conversation_id, first_id, job_id = first_job_then_second_message(client, test_state, provider, args, wait=True)
    both_done(client, conversation_id)
    returns = [part for message in json.loads(saved_history(test_state, first_id)) for part in message["parts"]
               if part.get("part_kind") == "tool-return" and part.get("tool_name") == "wait_for_generation"]
    assert [(part["content"]["status"], part["content"]["generation_id"]) for part in returns] == [("still running", job_id)]


# 5
@gemini
def test_the_next_turn_is_told_which_earlier_jobs_are_still_running(client, test_state, setup_agent):
    """Bug: the assistant forgets the running video and queues it again."""
    provider, args = setup_agent
    conversation_id, _, job_id = first_job_then_second_message(client, test_state, provider, args, wait=True)
    both_done(client, conversation_id)
    note = provider.instructions[-1]
    assert "earlier messages in this chat queued are still running" in note
    assert f'"generation_id":"{job_id}","job_number":1' in note


# 6
@gemini
def test_a_job_finishing_after_steering_does_not_start_a_follow_up(client, test_state, setup_agent):
    """Bug: when the video finishes, the closed run wakes and answers again on top of the new turn."""
    provider, args = setup_agent
    conversation_id, _, job_id = first_job_then_second_message(client, test_state, provider, args, wait=True)
    both_done(client, conversation_id)
    calls = len(provider.messages)
    finish_job(test_state, job_id)
    time.sleep(0.5)
    chat = client.get(chat_url(conversation_id)).json()
    assert len(chat["turns"]) == 2 and settled(chat)
    assert len(provider.messages) == calls


# 7
@local
@pytest.mark.parametrize("wait", [False, True])
def test_the_local_assistant_is_never_steered_past_its_jobs(client, test_state, setup_agent, wait):
    """Bug: the local model starts on the GPU while the video it queued is rendering."""
    provider, args = setup_agent
    conversation_id, _, _ = first_job_then_second_message(client, test_state, provider, args, wait=wait)
    assert_second_message_held(client, conversation_id)


# 8
@gemini
def test_the_steering_switch_is_saved_and_comes_back_after_a_restart(client, test_state, setup_agent):
    """Bug: the switch shows on, but the next start forgets it."""
    assert client.put(LIMITS, json={"steer": True}).status_code == 200
    assert client.get(LIMITS).json()["steer"] is True
    test_state.state.app_settings.assistant_steer = False
    assert test_state.settings.load_settings(AppSettings()).assistant_steer is True
