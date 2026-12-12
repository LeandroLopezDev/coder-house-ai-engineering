"""Cliente de OpenAI (Chat Completions, versión asíncrona)."""

from collections.abc import AsyncIterator
from typing import Any

import httpx2
import openai
from openai import AsyncOpenAI

from clients.base import BaseLLMClient
from schemas import ChatMessage, ModelConfig


class OpenAIClient(BaseLLMClient):
    name = "OpenAI"

    def __init__(
        self,
        api_key: str,
        model: str,
        config: ModelConfig | None = None,
        *,
        base_url: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        super().__init__(model, config)
        # El SDK reintenta solo (con espera exponencial) ante errores de red,
        # 429 y 5xx. Recién si se agotan los reintentos lanza la excepción.
        self._client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, timeout=timeout, max_retries=max_retries
        )

    def _request(self, messages: list[ChatMessage]) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [m.model_dump() for m in messages],
            "temperature": self.config.temperature,
            "max_completion_tokens": self.config.max_tokens,
        }

    async def generate(self, messages: list[ChatMessage]) -> str:
        try:
            response = await self._client.chat.completions.create(**self._request(messages))
        except (openai.OpenAIError, httpx2.HTTPError) as exc:
            return self._error(self._describe(exc))

        choice = response.choices[0]
        return choice.message.content or self._empty(choice.finish_reason)

    async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        received = False
        finish_reason: str | None = None
        try:
            response = await self._client.chat.completions.create(
                **self._request(messages), stream=True
            )
            async with response:
                async for chunk in response:
                    if not chunk.choices:
                        continue
                    choice = chunk.choices[0]
                    finish_reason = choice.finish_reason or finish_reason
                    if choice.delta.content:
                        received = True
                        yield choice.delta.content
        except (openai.OpenAIError, httpx2.HTTPError) as exc:
            # Puede fallar a mitad del stream: el aviso va como último fragmento.
            yield ("\n" if received else "") + self._error(self._describe(exc))
            return

        if not received:
            yield self._empty(finish_reason)

    async def aclose(self) -> None:
        await self._client.close()

    def _empty(self, finish_reason: str | None) -> str:
        if finish_reason == "length":
            return self._error("se agotó max_tokens antes de generar texto; subí el límite.")
        return self._error(f"respuesta sin texto (finish_reason={finish_reason}).")

    def _describe(self, exc: Exception) -> str:
        # El orden importa: APITimeoutError es subclase de APIConnectionError.
        match exc:
            case openai.APITimeoutError():
                return "la API tardó demasiado en responder."
            case openai.APIConnectionError() | httpx2.HTTPError():
                return "error de red: no se pudo conectar o se cortó la conexión."
            case openai.RateLimitError():
                return "límite de tasa o de cuota alcanzado; probá de nuevo más tarde."
            case openai.AuthenticationError():
                return "API key inválida."
            case openai.APIStatusError():
                return f"la API respondió HTTP {exc.status_code}: {exc.message}"
            case _:
                return f"error del SDK: {exc}"
