"""Cliente de Anthropic (Messages API, versión asíncrona)."""

from collections.abc import AsyncIterator
from typing import Any

import anthropic
import httpx2
from anthropic import AsyncAnthropic

from clients.base import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class AnthropicClient(BaseLLMClient):
    """Nota: `config.temperature` no se envía.

    La versión actual de la API de Anthropic rechaza ese parámetro.
    """

    name = "Anthropic"

    def __init__(
        self,
        api_key: str,
        model: str,
        config: ModelConfig | None = None,
        *,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        super().__init__(model, config)
        self._client = AsyncAnthropic(api_key=api_key, timeout=timeout, max_retries=max_retries)

    def _request(self, messages: list[ChatMessage]) -> dict[str, Any]:
        # Anthropic recibe las instrucciones de sistema aparte de la conversación.
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.config.max_tokens,
            "messages": [m.model_dump() for m in messages if m.role != "system"],
        }
        if system:
            request["system"] = system
        return request

    async def generate(self, messages: list[ChatMessage]) -> str:
        try:
            response = await self._client.messages.create(**self._request(messages))
        except (anthropic.AnthropicError, httpx2.HTTPError) as exc:
            return self._error(self._describe(exc))

        text = "".join(block.text for block in response.content if block.type == "text")
        return text or self._empty(response.stop_reason)

    async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        received = False
        try:
            async with self._client.messages.stream(**self._request(messages)) as response:
                async for text in response.text_stream:
                    received = True
                    yield text
                final = await response.get_final_message()
        except (anthropic.AnthropicError, httpx2.HTTPError) as exc:
            yield ("\n" if received else "") + self._error(self._describe(exc))
            return

        if not received:
            yield self._empty(final.stop_reason)

    async def aclose(self) -> None:
        await self._client.close()

    def _empty(self, stop_reason: str | None) -> str:
        if stop_reason == "max_tokens":
            return self._error("se agotó max_tokens antes de generar texto; subí el límite.")
        return self._error(f"respuesta sin texto (stop_reason={stop_reason}).")

    def _describe(self, exc: Exception) -> str:
        match exc:
            case anthropic.APITimeoutError():
                return "la API tardó demasiado en responder."
            case anthropic.APIConnectionError() | httpx2.HTTPError():
                return "error de red: no se pudo conectar o se cortó la conexión."
            case anthropic.RateLimitError():
                return "límite de tasa o de cuota alcanzado; probá de nuevo más tarde."
            case anthropic.AuthenticationError():
                return "API key inválida."
            case anthropic.APIStatusError():
                return f"la API respondió HTTP {exc.status_code}: {exc.message}"
            case _:
                return f"error del SDK: {exc}"
