"""Cliente para un modelo local servido por LM Studio.

LM Studio expone una API compatible con la de OpenAI, así que alcanza con
heredar de OpenAIClient y apuntar a otra base_url.
"""

from typing import Any

from clients.openai_client import OpenAIClient
from schemas import ChatMessage, ModelConfig


class LMStudioClient(OpenAIClient):
    name = "LM Studio"

    def __init__(
        self,
        model: str,
        config: ModelConfig | None = None,
        *,
        base_url: str,
        reasoning_effort: str,
        timeout: float = 300.0,
    ) -> None:
        # El servidor local no valida la key, pero el SDK exige que haya una.
        # El timeout es alto porque el primer pedido puede tener que cargar el modelo.
        super().__init__("lm-studio", model, config, base_url=base_url, timeout=timeout)
        self.reasoning_effort = reasoning_effort

    def _request(self, messages: list[ChatMessage]) -> dict[str, Any]:
        request = super()._request(messages)
        # LM Studio usa el nombre clásico del parámetro.
        request["max_tokens"] = request.pop("max_completion_tokens")
        # "none" apaga el razonamiento: la respuesta empieza casi enseguida.
        request["reasoning_effort"] = self.reasoning_effort
        return request
