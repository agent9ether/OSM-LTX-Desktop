"""OSM: assistant limits set in the assistant window, and compacting a long chat."""

from __future__ import annotations

import pytest
from pydantic_ai.messages import ModelMessagesTypeAdapter

from assistant_limits import ASSISTANT_LIMITS
from services.sqlite_store import SqliteStore
import time

from tests.test_assistant import (  # noqa: F401  # pyright: ignore[reportUnusedImport]
    _LMStudio, _loaded, _use_server, call, finish_job, request_body, say, setup_agent,
)

LIMITS = "/api/assistant/limits"
SUMMARY = "Project summary: Maya and Daniel are the cast; ten reference sheets are approved; next is scene 3."
# Fits the local assistant's 32 KB history beside the instructions, so only compacting removes it.
OLD_DETAIL = "Here is the full plan. " + "old-detail " * 1200
# Over 16 KB but well under the 128 KB a large server context gets.
OLD_BIG = "Here is the full plan. " + "old-detail " * 3600


def turn(client, provider, text="Hello", conversation_id=None, *responses):
    provider.responses.extend(responses or [say("Done.")])
    body = request_body(text)
    if conversation_id is not None:
        body["conversation_id"] = conversation_id
    response = client.post("/api/assistant/turn", json=body)
    assert response.status_code == 200, response.text
    return body, response


def sent(provider) -> str:
    """What the model received in its last call."""
    return ModelMessagesTypeAdapter.dump_json(provider.messages[-1]).decode()


def wait_until_complete(client, run_id):
    deadline = time.monotonic() + 10
    while client.get(f"/api/assistant/runs/{run_id}").json()["status"] != "complete":
        assert time.monotonic() < deadline, "the run did not finish"
        time.sleep(0.05)


def summary_calls(provider) -> int:
    return sum("compact" in instructions.lower() and "summary" in instructions.lower() for instructions in provider.instructions)


# --- Reply length -------------------------------------------------------------------------------


# 1
@pytest.mark.parametrize("models", [[_loaded("org/qwen3-27b", 144384)], None])
def test_the_server_gets_8192_reply_tokens_with_a_large_context(client, test_state, fake_services, models):
    """Bug: the server stays at 2,048 tokens a reply, so long thinking plus a long tool call fails.
    A server that reports no context (None) gets the same."""
    with _LMStudio(models) as lm:
        _use_server(test_state, lm.url)
        turn(client, fake_services.assistant_provider)
    assert fake_services.assistant_provider.settings[-1]["max_tokens"] == 8192


# 2
def test_a_small_server_context_keeps_the_reply_cap_at_an_eighth_of_it(client, test_state, fake_services):
    """Bug: the reply cap grows past what a small context can hold beside the history."""
    # An 8K context cannot hold a turn's instructions at all, so this reads the limit OSM would send.
    with _LMStudio([_loaded("org/qwen3-27b", 8192)]) as lm:
        _use_server(test_state, lm.url)
        reply = client.get(LIMITS).json()["effective"]["reply_tokens"]
    assert 0 < reply <= 8192 // 8


# 3
def test_local_and_gemini_keep_2048_reply_tokens(client, setup_agent):
    provider, _ = setup_agent
    turn(client, provider)
    assert provider.settings[-1]["max_tokens"] == ASSISTANT_LIMITS.output_tokens == 2048


# 4
def test_a_reply_length_set_in_the_window_is_used_next_turn(client, setup_agent):
    provider, _ = setup_agent
    assert client.put(LIMITS, json={"reply_tokens": 12000}).status_code == 200
    turn(client, provider)
    assert provider.settings[-1]["max_tokens"] == 12000


# 5
@pytest.mark.parametrize("field,value", [("reply_tokens", 0), ("reply_tokens", 1_000_000), ("jobs", 500), ("history_kb", 1)])
def test_an_out_of_range_limit_is_refused_and_not_saved(client, test_state, field, value):
    before = client.get(LIMITS).json()
    response = client.put(LIMITS, json={field: value})
    assert response.status_code == 422
    assert client.get(LIMITS).json() == before


# 6
def test_steps_and_jobs_per_request_follow_the_window(client, test_state, setup_agent):
    """Bug: a raised job limit still stops at job 12, or a lowered step limit is not respected."""
    provider, args = setup_agent
    assert client.put(LIMITS, json={"model_requests": 2}).status_code == 200
    _, paused = turn(client, provider, "List the models", None, *(call("list_video_models") for _ in range(4)))
    assert paused.json()["status"] == "paused"
    provider.responses.clear()

    store = SqliteStore(test_state.config.app_data_dir)
    assert client.put(LIMITS, json={"model_requests": None, "jobs": 14}).status_code == 200
    turn(client, provider, "Make clip 13", None, call("generate_video", {"params": args, "job_number": 13}), say("Queued."))
    assert store.has_queued()


# 7
def test_a_history_size_set_in_the_window_replaces_the_lm_studio_figure_until_auto(client, test_state, fake_services):
    provider = fake_services.assistant_provider
    with _LMStudio([_loaded("org/qwen3-27b", 144384)]) as lm:
        _use_server(test_state, lm.url)
        # Trimming is kept in the saved history, so "Auto" is checked on a fresh chat.
        assert client.put(LIMITS, json={"history_kb": 16}).status_code == 200
        first, _ = turn(client, provider, "Plan the project", None, say(OLD_BIG))
        turn(client, provider, "Continue", first["conversation_id"])
        trimmed = sent(provider)
        assert client.put(LIMITS, json={"history_kb": None}).status_code == 200
        second, _ = turn(client, provider, "Plan another project", None, say(OLD_BIG))
        turn(client, provider, "Continue", second["conversation_id"])
        auto = sent(provider)
    assert "old-detail" not in trimmed
    assert "old-detail" in auto


# 8
def test_the_limits_show_what_is_in_effect_and_reset_restores_the_defaults(client, test_state):
    with _LMStudio([_loaded("org/qwen3-27b", 144384)]) as lm:
        _use_server(test_state, lm.url)
        assert client.put(LIMITS, json={"reply_tokens": 4000, "jobs": 20, "auto_compact": True}).status_code == 200
        changed = client.get(LIMITS).json()
        assert client.put(LIMITS, json={}).status_code == 200
        reset = client.get(LIMITS).json()
    assert (changed["effective"]["reply_tokens"], changed["effective"]["jobs"], changed["auto_compact"]) == (4000, 20, True)
    assert changed["server_context_tokens"] == 144384
    assert reset["effective"] == reset["defaults"]
    assert reset["defaults"]["reply_tokens"] == 8192 and reset["defaults"]["history_kb"] == 128
    assert reset["auto_compact"] is False


# --- Compact ------------------------------------------------------------------------------------


def _long_chat(client, provider, args):
    """A chat whose first exchange queued a job and wrote a long plan."""
    first, response = turn(client, provider, "Plan the whole project", None, say(OLD_DETAIL))
    _, latest = turn(client, provider, "Now the latest step", first["conversation_id"], say("Latest answer."))
    return first["conversation_id"], latest


# 9
def test_after_compacting_the_next_turn_sends_the_summary_and_latest_exchange(client, setup_agent):
    provider, args = setup_agent
    conversation, _ = _long_chat(client, provider, args)
    provider.responses.append(say(SUMMARY))
    compacted = client.post(f"/api/assistant/conversations/{conversation}/compact")
    assert compacted.status_code == 200, compacted.text
    assert compacted.json()["summary"] == SUMMARY
    turn(client, provider, "What's next?", conversation)
    payload = sent(provider)
    assert SUMMARY in payload and "Now the latest step" in payload and "Latest answer." in payload
    assert "old-detail" not in payload


# 10
def test_earlier_jobs_stay_reachable_after_compacting(client, test_state, setup_agent):
    provider, args = setup_agent
    first, queued = turn(client, provider, "Make a clip", None, call("generate_video", args))
    generation_id = queued.json()["generation_ids"][0]
    provider.responses.append(say("Your clip is ready."))  # before the job ends: it resumes the run at once
    finish_job(test_state, generation_id)
    wait_until_complete(client, first["request_id"])
    turn(client, provider, "Plan more " + "x" * 10, first["conversation_id"], say(OLD_DETAIL))
    turn(client, provider, "Latest", first["conversation_id"])
    provider.responses.append(say(SUMMARY))
    assert client.post(f"/api/assistant/conversations/{first['conversation_id']}/compact").status_code == 200
    turn(client, provider, "Show the first clip", first["conversation_id"])
    assert generation_id in sent(provider)


# 11
def test_compacting_while_a_turn_is_running_is_refused(client, test_state, setup_agent):
    provider, args = setup_agent
    body, waiting = turn(client, provider, "Make a clip", None, call("generate_video", args))
    assert waiting.json()["status"] == "waiting"
    before = SqliteStore(test_state.config.app_data_dir).get_assistant_run(body["request_id"]).payload  # pyright: ignore[reportOptionalMemberAccess]
    response = client.post(f"/api/assistant/conversations/{body['conversation_id']}/compact")
    assert response.status_code == 409
    assert SqliteStore(test_state.config.app_data_dir).get_assistant_run(body["request_id"]).payload == before  # pyright: ignore[reportOptionalMemberAccess]


# 12
def test_a_failed_summary_leaves_the_history_as_it_was(client, setup_agent):
    provider, args = setup_agent
    conversation, _ = _long_chat(client, provider, args)
    provider.responses.append(RuntimeError("model crashed"))
    response = client.post(f"/api/assistant/conversations/{conversation}/compact")
    assert response.status_code == 502
    turn(client, provider, "What's next?", conversation)
    assert "old-detail" in sent(provider)


# 13
@pytest.mark.parametrize("history_kb,compacts", [(16, True), (512, False)])
def test_auto_compact_runs_past_80_percent_of_the_history_limit_only(client, setup_agent, history_kb, compacts):
    provider, args = setup_agent
    conversation, _ = _long_chat(client, provider, args)
    assert client.put(LIMITS, json={"history_kb": history_kb, "auto_compact": True}).status_code == 200
    calls_before = summary_calls(provider)
    provider.responses.extend([say(SUMMARY), say("Done.")] if compacts else [say("Done.")])
    turn(client, provider, "Keep going", conversation)
    assert (summary_calls(provider) > calls_before) is compacts
    assert (SUMMARY in sent(provider)) is compacts
