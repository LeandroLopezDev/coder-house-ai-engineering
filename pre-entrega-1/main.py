"""Script de validación: la misma pregunta en modo normal y en streaming."""

import asyncio
import sys
import time

from manager import AsyncLLMManager
from schemas import ChatMessage, ModelConfig

QUESTION = "¿Qué es la entropía?"


async def main() -> int:
    try:
        manager = AsyncLLMManager(model_config=ModelConfig(temperature=0.7, max_tokens=4096))
        client = manager.create_client()
    except ValueError as exc:  # incluye el ValidationError de Pydantic
        print(f"Error de configuración: {exc}")
        return 1

    messages = [
        ChatMessage(role="system", content="Respondé en español, en tres oraciones como máximo."),
        ChatMessage(role="user", content=QUESTION),
    ]

    print(f"Proveedor: {client.name} | Modelo: {client.model}")
    print(f"Pregunta: {QUESTION}")

    try:
        print("\n--- Modo normal ---")
        start = time.perf_counter()
        print(await client.generate(messages))
        print(f"({time.perf_counter() - start:.1f} s)")

        print("\n--- Modo streaming ---")
        start = time.perf_counter()
        first_token: float | None = None
        async for token in client.stream(messages):
            if first_token is None:
                first_token = time.perf_counter() - start
            print(token, end="", flush=True)
        print(f"\n(primer fragmento a los {first_token or 0:.1f} s, "
              f"total {time.perf_counter() - start:.1f} s)")
    finally:
        await client.aclose()

    return 0


if __name__ == "__main__":
    # La consola de Windows no siempre usa UTF-8 y el modelo puede devolver cualquier carácter.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(asyncio.run(main()))
