"""Interfaz común de todos los proveedores."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from schemas import ChatMessage, ModelConfig


class BaseLLMClient(ABC):
    """Todos los clientes exponen generate() y stream() con la misma firma.

    Ninguno de los dos lanza excepciones por fallos de la API: devuelven
    un mensaje que empieza con ERROR_PREFIX.
    """

    ERROR_PREFIX = "[ERROR]"
    name: str

    def __init__(self, model: str, config: ModelConfig | None = None) -> None:
        self.model = model
        self.config = config or ModelConfig()

    @abstractmethod
    async def generate(self, messages: list[ChatMessage]) -> str:
        """Devuelve la respuesta completa."""

    @abstractmethod
    def stream(self, messages: list[ChatMessage]) -> AsyncIterator[str]:
        """Devuelve fragmentos de texto a medida que llegan.

        Se implementa como generador asíncrono (`async def` con `yield`).
        """

    async def aclose(self) -> None:
        """Libera las conexiones del cliente, si las hay."""

    def _error(self, detail: str) -> str:
        return f"{self.ERROR_PREFIX} {self.name}: {detail}"
