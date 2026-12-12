"""Cliente simulado: no usa red ni API keys."""

import asyncio
from collections.abc import AsyncIterator

from clients.base import BaseLLMClient
from schemas import ChatMessage


class MockClient(BaseLLMClient):
    name = "Mock"

    async def generate(self, messages: list[ChatMessage]) -> str:
        await asyncio.sleep(0.2)
        return self._answer(messages)

    async def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        for word in self._answer(messages).split(" "):
            await asyncio.sleep(0.05)
            yield word + " "

    def _answer(self, messages: list[ChatMessage]) -> str:
        return f"Respuesta simulada a: {messages[-1].content}"
