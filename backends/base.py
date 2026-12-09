from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any


class BadRequestError(ValueError):
    """The request cannot be sent to the backend (e.g. no usable message content).

    The server turns this into an HTTP 400 instead of a 500.
    """


@dataclass
class ToolCall:
    """A complete tool call requested by the model, in OpenAI terms."""

    id: str
    name: str
    arguments: str  # JSON text, as in OpenAI's function.arguments


@dataclass
class ToolCallDelta:
    """Part of a streamed tool call.

    The first delta of a call carries `id` and `name`. Later deltas only add `arguments`
    text. `index` numbers the tool calls of one reply from 0, as OpenAI streaming does.
    """

    index: int
    id: str | None = None
    name: str | None = None
    arguments: str = ""


@dataclass
class Completion:
    """A finished reply plus why it ended (an OpenAI finish_reason value)."""

    text: str
    finish_reason: str = "stop"
    tool_calls: list[ToolCall] = field(default_factory=list)


class TextStream:
    """Async iterator of reply parts that also records why the reply ended.

    Each item is either a text chunk (`str`) or a `ToolCallDelta`.
    `finish_reason` is an OpenAI value ("stop", "length", "tool_calls", "content_filter")
    and is only set once the backend has reported it, normally just before iteration ends.
    """

    def __init__(self) -> None:
        self.finish_reason: str | None = None
        # Set when the backend failed after the reply had already started streaming.
        self.error: str | None = None
        self._source: AsyncIterator[str | ToolCallDelta] | None = None

    def attach(self, source: AsyncIterator[str | ToolCallDelta]) -> "TextStream":
        self._source = source
        return self

    def __aiter__(self) -> "TextStream":
        return self

    async def __anext__(self) -> str | ToolCallDelta:
        if self._source is None:
            raise StopAsyncIteration
        return await self._source.__anext__()

    async def aclose(self) -> None:
        close = getattr(self._source, "aclose", None)
        if close is not None:
            await close()


class Backend(ABC):
    @abstractmethod
    async def complete(self, messages: list[dict[str, Any]], **kwargs) -> str:
        """Send messages and return the assistant reply as plain text."""

    async def complete_full(self, messages: list[dict[str, Any]], **kwargs) -> Completion:
        """Like complete(), but also reports why the reply ended."""
        return Completion(await self.complete(messages, **kwargs))

    @abstractmethod
    async def stream(self, messages: list[dict[str, Any]], **kwargs) -> TextStream:
        """Start a streamed reply and return an async iterator of text chunks and tool call deltas."""

    @abstractmethod
    def model_card(self) -> dict[str, Any]:
        """Return an OpenAI-compatible model object."""
