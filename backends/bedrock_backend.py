import asyncio
import json
import re
from collections.abc import AsyncIterator
from typing import Any

import boto3
from botocore.config import Config

from backends.base import Backend, BadRequestError, Completion, TextStream, ToolCall, ToolCallDelta

# Bedrock Converse stopReason -> OpenAI finish_reason. Unknown values map to "stop".
_FINISH_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "tool_calls",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "guardrail_intervened": "content_filter",
    "content_filtered": "content_filter",
    "refusal": "content_filter",
}


def _finish_reason(stop_reason: str | None) -> str:
    return _FINISH_REASONS.get(stop_reason or "", "stop")


# Converse stream events that report a failure after the response has started.
_STREAM_ERROR_EVENTS = (
    "internalServerException",
    "modelStreamErrorException",
    "serviceUnavailableException",
    "throttlingException",
    "validationException",
)

# Bedrock's limits for tool names and tool call ids.
_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_TOOL_ID_INVALID = re.compile(r"[^a-zA-Z0-9_.:-]")


class BedrockBackend(Backend):
    def __init__(
        self,
        model_id: str,
        region: str = "eu-north-1",
        max_tokens: int = 64000,
        timeout: int = 300,
        forward_sampling_params: bool = False,
        min_tokens: int = 0,
    ):
        self.model_id = model_id
        self.region = region
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        # Claude Sonnet 5.5 rejects temperature/top_p/top_k with a 400 error, so they are
        # dropped by default. Enable only for models that still accept them.
        self.forward_sampling_params = forward_sampling_params
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(
                # Longest silence (seconds) allowed while waiting on Bedrock. For streamed
                # replies this applies between chunks; for non-streamed replies it covers
                # the whole generation.
                read_timeout=timeout,
                # Retries after the first attempt. Keep this low so one slow call cannot
                # hang the proxy for many minutes: 1 retry means at most 2 x read_timeout.
                retries={"max_attempts": 1, "mode": "standard"},
            ),
        )

    async def complete(self, messages: list[dict[str, Any]], **kwargs) -> str:
        return (await self.complete_full(messages, **kwargs)).text

    async def complete_full(self, messages: list[dict[str, Any]], **kwargs) -> Completion:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._invoke, messages, kwargs)

    async def stream(self, messages: list[dict[str, Any]], **kwargs) -> TextStream:
        # The Bedrock stream is opened before this returns, so errors such as missing
        # credentials or an unknown model are raised here, before the HTTP response starts.
        loop = asyncio.get_running_loop()
        response = await loop.run_in_executor(None, self._open_stream, messages, kwargs)
        state = TextStream()
        return state.attach(self._iter_stream(response["stream"], state))

    def _inference_config(self, params: dict[str, Any]) -> dict[str, Any]:
        """Map OpenAI-style sampling parameters to Bedrock's inferenceConfig."""
        max_tokens = params.get("max_tokens")
        if isinstance(max_tokens, int) and max_tokens > 0:
            # Never exceed the configured ceiling, and never go below the floor. Some clients
            # send a small cap (e.g. 4096) that the model's reasoning alone can use up.
            max_tokens = max(min(max_tokens, self.max_tokens), min(self.min_tokens, self.max_tokens))
        else:
            max_tokens = self.max_tokens
        config: dict[str, Any] = {"maxTokens": max_tokens}

        if self.forward_sampling_params:
            temperature = params.get("temperature")
            top_p = params.get("top_p")
            if temperature is not None:
                # OpenAI allows 0-2, Bedrock Claude models only 0-1.
                config["temperature"] = min(max(float(temperature), 0.0), 1.0)
            elif top_p is not None:
                # Some Claude models reject temperature and topP together, so topP is only
                # sent when no temperature was given.
                config["topP"] = min(max(float(top_p), 0.0), 1.0)

        stop = params.get("stop")
        if isinstance(stop, str):
            stop = [stop]
        if isinstance(stop, list):
            sequences = [s for s in stop if isinstance(s, str) and s.strip()]
            if sequences:
                config["stopSequences"] = sequences[:4]
        return config

    def _request_kwargs(self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        tool_config = _tool_config(params.get("tools"), params.get("tool_choice"))
        # Without a toolConfig Bedrock rejects toolUse/toolResult blocks, so earlier tool
        # calls are then written into the conversation as plain text instead.
        bedrock_messages, system = _convert_messages(messages, native_tools=tool_config is not None)
        if not bedrock_messages:
            raise BadRequestError("No usable content found in the messages (only empty or image content).")
        kwargs: dict[str, Any] = {
            "modelId": self.model_id,
            "messages": bedrock_messages,
            "inferenceConfig": self._inference_config(params),
        }
        if system:
            kwargs["system"] = system
        if tool_config:
            kwargs["toolConfig"] = tool_config
        return kwargs

    def _invoke(self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None) -> Completion:
        response = self._client.converse(**self._request_kwargs(messages, params))
        stop_reason = response.get("stopReason")
        print(f"[bedrock] completed, stopReason={stop_reason} usage={response.get('usage')}", flush=True)
        content = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(b.get("text", "") for b in content if "text" in b)
        tool_calls = [
            ToolCall(
                id=b["toolUse"]["toolUseId"],
                name=b["toolUse"]["name"],
                arguments=json.dumps(b["toolUse"].get("input") or {}),
            )
            for b in content
            if "toolUse" in b
        ]
        return Completion(text, _finish_reason(stop_reason), tool_calls)

    def _open_stream(self, messages: list[dict[str, Any]], params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._client.converse_stream(**self._request_kwargs(messages, params))

    async def _iter_stream(self, events: Any, state: TextStream) -> AsyncIterator[str | ToolCallDelta]:
        # boto3 event streams block while waiting for data, so each event is read in a
        # worker thread to keep the event loop free for other requests.
        loop = asyncio.get_running_loop()
        iterator = iter(events)
        # Counts of delta types seen (text, reasoningContent, toolUse). Shows what the model
        # spent its output tokens on when a reply contains no text.
        delta_kinds: dict[str, int] = {}
        # Bedrock numbers all content blocks of a reply; OpenAI numbers only tool calls.
        # Maps Bedrock's contentBlockIndex to the OpenAI tool call index.
        tool_index: dict[int, int] = {}
        tool_has_input: dict[int, bool] = {}
        try:
            while True:
                try:
                    event = await loop.run_in_executor(None, next, iterator, None)
                except Exception as exc:
                    # The HTTP 200 has already been sent, so the error cannot become a
                    # status code. Record it so the server can send an error frame.
                    print(f"[bedrock] stream error: {type(exc).__name__}: {exc}", flush=True)
                    state.error = f"{type(exc).__name__}: {exc}"
                    return
                if event is None:
                    return
                # Errors can also arrive as events instead of raised exceptions.
                for name in _STREAM_ERROR_EVENTS:
                    if name in event:
                        message = event[name].get("message", "") if isinstance(event[name], dict) else ""
                        print(f"[bedrock] stream error event {name}: {message}", flush=True)
                        state.error = f"{name}: {message}".strip()
                        return
                if "messageStop" in event:
                    stop_reason = event["messageStop"].get("stopReason")
                    state.finish_reason = _finish_reason(stop_reason)
                    print(
                        f"[bedrock] stream finished, stopReason={stop_reason}, delta kinds={delta_kinds}",
                        flush=True,
                    )
                elif "metadata" in event:
                    print(f"[bedrock] usage={event['metadata'].get('usage')}", flush=True)
                elif "contentBlockStart" in event:
                    block = event["contentBlockStart"]
                    tool_use = block.get("start", {}).get("toolUse")
                    if tool_use:
                        position = block.get("contentBlockIndex", 0)
                        tool_index[position] = len(tool_index)
                        tool_has_input[position] = False
                        yield ToolCallDelta(tool_index[position], id=tool_use["toolUseId"], name=tool_use["name"])
                elif "contentBlockStop" in event:
                    position = event["contentBlockStop"].get("contentBlockIndex", 0)
                    if position in tool_index and not tool_has_input[position]:
                        # A tool called without arguments streams no input. Send an empty
                        # JSON object so the client can still parse the arguments.
                        yield ToolCallDelta(tool_index[position], arguments="{}")

                block = event.get("contentBlockDelta", {})
                delta = block.get("delta", {})
                for kind in delta:
                    delta_kinds[kind] = delta_kinds.get(kind, 0) + 1
                if "text" in delta:
                    yield delta["text"]
                elif "toolUse" in delta:
                    position = block.get("contentBlockIndex", 0)
                    if position in tool_index:
                        tool_has_input[position] = True
                        yield ToolCallDelta(tool_index[position], arguments=delta["toolUse"].get("input", ""))
        finally:
            # Runs on normal end, errors and client disconnects. Closing the HTTP response
            # releases the connection and lets a blocked worker thread return early.
            close = getattr(events, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass

    def model_card(self) -> dict[str, Any]:
        return {
            "id": self.model_id,
            "object": "model",
            "created": 1700000000,
            "owned_by": "bedrock",
            "display_name": self.model_id,
            "name": self.model_id,
        }


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, str):
                parts.append(b)
            elif isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text"):
                text = b.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return " ".join(parts)
    return ""


# --- Tools ---

def _tool_config(tools: Any, tool_choice: Any) -> dict[str, Any] | None:
    """Convert OpenAI `tools` and `tool_choice` to a Bedrock toolConfig.

    Returns None when the request offers no tools or sets tool_choice to "none".
    """
    if not tools or tool_choice == "none":
        return None
    if not isinstance(tools, list):
        raise BadRequestError("'tools' must be a list.")

    specs = []
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(tool, dict) or tool.get("type", "function") != "function" or not isinstance(function, dict):
            raise BadRequestError(f"Only tools of type 'function' are supported, got: {json.dumps(tool)[:200]}")
        name = function.get("name")
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
            raise BadRequestError(
                f"Tool name {name!r} is not accepted by Bedrock: use 1-64 letters, digits, '_' or '-'."
            )
        schema = function.get("parameters")
        if not isinstance(schema, dict) or not schema:
            schema = {"type": "object", "properties": {}}
        spec: dict[str, Any] = {"name": name, "inputSchema": {"json": schema}}
        description = function.get("description")
        if isinstance(description, str) and description.strip():
            spec["description"] = description
        specs.append({"toolSpec": spec})

    config: dict[str, Any] = {"tools": specs}
    if tool_choice in (None, "auto"):
        config["toolChoice"] = {"auto": {}}
    elif tool_choice == "required":
        config["toolChoice"] = {"any": {}}
    elif isinstance(tool_choice, dict) and isinstance(tool_choice.get("function"), dict):
        name = tool_choice["function"].get("name")
        if name not in {s["toolSpec"]["name"] for s in specs}:
            raise BadRequestError(f"tool_choice names tool {name!r}, which is not in 'tools'.")
        config["toolChoice"] = {"tool": {"name": name}}
    else:
        raise BadRequestError(f"Unsupported tool_choice: {json.dumps(tool_choice)[:200]}")
    return config


def _safe_tool_id(tool_id: Any) -> str:
    """Make an id that fits Bedrock's pattern. The same input always gives the same id."""
    text = _TOOL_ID_INVALID.sub("_", str(tool_id or "")) or "call"
    return text[:64]


def _tool_arguments(arguments: Any) -> dict[str, Any]:
    """Parse OpenAI's JSON argument text into the object Bedrock expects."""
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError:
        return {"raw_arguments": arguments}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _tool_calls_of(message: dict[str, Any]) -> list[dict[str, Any]]:
    calls = message.get("tool_calls")
    if not isinstance(calls, list):
        return []
    return [c for c in calls if isinstance(c, dict) and isinstance(c.get("function"), dict)]


# --- Message conversion ---

def _append_block(bedrock_msgs: list[dict], role: str, block: dict[str, Any]) -> None:
    """Add a content block. Bedrock requires alternating turns, so a block for the same
    role as the previous message is added to that message (text is joined with a newline)."""
    if bedrock_msgs and bedrock_msgs[-1]["role"] == role:
        content = bedrock_msgs[-1]["content"]
        if "text" in block and content and "text" in content[-1]:
            content[-1]["text"] += "\n" + block["text"]
        else:
            content.append(block)
    else:
        bedrock_msgs.append({"role": role, "content": [block]})


def _convert_messages(
    messages: list[dict[str, Any]], native_tools: bool = False
) -> tuple[list[dict], list[dict] | None]:
    """Convert OpenAI-style messages to Bedrock converse format.

    With `native_tools`, assistant tool calls become toolUse blocks and `tool` messages become
    toolResult blocks. Without it, both are written as plain text so the context is kept.
    """
    bedrock_msgs: list[dict] = []
    system = []
    tool_names: dict[str, str] = {}  # tool call id -> tool name, for text rendering

    for m in messages:
        role = m.get("role", "")
        text = _extract_text(m.get("content") or m.get("output", ""))

        if role in ("system", "developer"):
            if text.strip():
                system.append({"text": text})

        elif role == "user":
            if text.strip():
                _append_block(bedrock_msgs, "user", {"text": text})

        elif role == "assistant":
            if text.strip():
                _append_block(bedrock_msgs, "assistant", {"text": text})
            for call in _tool_calls_of(m):
                function = call["function"]
                name = function.get("name") or "tool"
                tool_names[str(call.get("id"))] = name
                if native_tools:
                    _append_block(bedrock_msgs, "assistant", {"toolUse": {
                        "toolUseId": _safe_tool_id(call.get("id")),
                        "name": name,
                        "input": _tool_arguments(function.get("arguments")),
                    }})
                else:
                    arguments = function.get("arguments") or "{}"
                    _append_block(bedrock_msgs, "assistant", {"text": f"[Tool call: {name} {arguments}]"})

        elif role == "tool":
            result = text if text.strip() else "(empty result)"
            if native_tools:
                _append_block(bedrock_msgs, "user", {"toolResult": {
                    "toolUseId": _safe_tool_id(m.get("tool_call_id")),
                    "content": [{"text": result}],
                }})
            else:
                name = tool_names.get(str(m.get("tool_call_id")), m.get("name") or "tool")
                _append_block(bedrock_msgs, "user", {"text": f"[Tool result: {name}]\n{result}"})

    # Some models reject a conversation that ends on an assistant turn (no prefill support),
    # which happens when the final user message was empty.
    while bedrock_msgs and bedrock_msgs[-1]["role"] == "assistant":
        bedrock_msgs.pop()

    # Bedrock requires the first message to be from the user
    if bedrock_msgs and bedrock_msgs[0]["role"] != "user":
        bedrock_msgs.insert(0, {"role": "user", "content": [{"text": "(continued)"}]})

    if native_tools:
        _pair_tool_blocks(bedrock_msgs)

    return bedrock_msgs, system if system else None


def _pair_tool_blocks(bedrock_msgs: list[dict]) -> None:
    """Make tool calls and results match the way Bedrock requires.

    Every toolUse must be answered by a toolResult in the next user message, and every
    toolResult must answer a toolUse in the assistant message just before it. Clients
    that trim long histories can break these pairs, which Bedrock rejects with a
    ValidationException. Unmatched results become text, missing results get a placeholder.
    """
    for i, message in enumerate(bedrock_msgs):
        if message["role"] != "user":
            continue
        previous = bedrock_msgs[i - 1] if i > 0 else None
        expected = [b["toolUse"]["toolUseId"] for b in previous["content"] if "toolUse" in b] if previous else []

        results, others = [], []
        for block in message["content"]:
            result = block.get("toolResult")
            if result is None:
                others.append(block)
            elif result["toolUseId"] in expected and result["toolUseId"] not in {r["toolResult"]["toolUseId"] for r in results}:
                results.append(block)
            else:
                text = result["content"][0]["text"]
                others.append({"text": f"[Tool result for an earlier call]\n{text}"})

        answered = {r["toolResult"]["toolUseId"] for r in results}
        for tool_id in expected:
            if tool_id not in answered:
                results.append({"toolResult": {
                    "toolUseId": tool_id,
                    "content": [{"text": "No result was returned for this tool call."}],
                    "status": "error",
                }})
        # Tool results go first, then any text the user added.
        message["content"] = _merge_text_blocks(results + others)


def _merge_text_blocks(blocks: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for block in blocks:
        if "text" in block and merged and "text" in merged[-1]:
            merged[-1] = {"text": merged[-1]["text"] + "\n" + block["text"]}
        else:
            merged.append(block)
    return merged
