"""Lee la configuración del archivo .env (como dotenv en Node)."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # La ruta completa permite ejecutar main.py desde cualquier carpeta
    model_config = SettingsConfigDict(
        env_file=Path(__file__).with_name(".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # una variable vacía usa el valor por defecto
        extra="ignore",
    )

    # Cada atributo se llena con la variable del mismo nombre (LLM_PROVIDER, OPENAI_API_KEY, ...)
    llm_provider: str = "mock"  # openai | anthropic | lmstudio | mock

    openai_api_key: SecretStr | None = None  # SecretStr: si lo imprimís muestra **********
    openai_model: str = "gpt-6-luna"

    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-haiku-5-5"

    lmstudio_base_url: str = "http://localhost:1234/v1"
    lmstudio_model: str = "qwen/qwen3.5-9b"
    lmstudio_reasoning_effort: str = "none"


# Creamos la configuración una sola vez; los demás archivos la importan
settings = Settings()
