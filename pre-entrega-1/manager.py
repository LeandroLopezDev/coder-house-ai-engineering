"""Factory que elige el proveedor según LLM_PROVIDER."""

from clients import (
    AnthropicClient,
    BaseLLMClient,
    LMStudioClient,
    MockClient,
    OpenAIClient,
)
from config import Settings, settings
from schemas import ModelConfig


class AsyncLLMManager:
    def __init__(
        self, config: Settings = settings, model_config: ModelConfig | None = None
    ) -> None:
        self.config = config
        self.model_config = model_config or ModelConfig()

    def create_client(self, provider: str | None = None) -> BaseLLMClient:
        """Devuelve el cliente del proveedor pedido (o el de LLM_PROVIDER).

        Lanza ValueError si el proveedor no existe o le falta la API key.
        """
        cfg = self.config
        provider = (provider or cfg.llm_provider).lower()

        match provider:
            case "openai":
                if not cfg.openai_api_key:
                    raise ValueError("Falta OPENAI_API_KEY en el archivo .env.")
                return OpenAIClient(
                    cfg.openai_api_key.get_secret_value(), cfg.openai_model, self.model_config
                )
            case "anthropic":
                if not cfg.anthropic_api_key:
                    raise ValueError("Falta ANTHROPIC_API_KEY en el archivo .env.")
                return AnthropicClient(
                    cfg.anthropic_api_key.get_secret_value(), cfg.anthropic_model, self.model_config
                )
            case "lmstudio":
                return LMStudioClient(
                    cfg.lmstudio_model,
                    self.model_config,
                    base_url=cfg.lmstudio_base_url,
                    reasoning_effort=cfg.lmstudio_reasoning_effort,
                )
            case "mock":
                return MockClient("mock", self.model_config)
            case _:
                raise ValueError(
                    f"LLM_PROVIDER inválido: {provider!r}. "
                    "Usá openai, anthropic, lmstudio o mock."
                )
