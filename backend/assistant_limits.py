from pydantic import BaseModel, ConfigDict


class AssistantLimits(BaseModel):
    model_config = ConfigDict(frozen=True)
    attachments: int = 8
    jobs: int = 12
    model_requests: int = 16
    tool_calls: int = 24
    shown_assets: int = 30
    discovery_assets: int = 10
    local_history_bytes: int = 32000
    cloud_history_bytes: int = 128000
    local_timeout_seconds: int = 180
    cloud_timeout_seconds: int = 60
    output_tokens: int = 2048
    # OSM: an OpenAI-compatible server (LM Studio) with a large context gets longer replies: thinking
    # models spend much of a reply on thinking before a tool call. At most an eighth of the context.
    server_output_tokens: int = 8192
    # OSM: ranges the assistant window accepts.
    min_output_tokens: int = 1024
    max_output_tokens: int = 32768
    min_history_kb: int = 16
    max_history_kb: int = 512
    max_model_requests: int = 64
    max_tool_calls: int = 96
    max_jobs: int = 40
    # Auto-compact once the history passes this share of its limit.
    auto_compact_fraction: float = 0.8


ASSISTANT_LIMITS = AssistantLimits()
