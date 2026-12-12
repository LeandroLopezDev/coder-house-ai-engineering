# Pre-entrega 1: Unified Async LLM Client

Cliente asíncrono que permite cambiar de proveedor de LLM sin tocar el resto del código.

| `LLM_PROVIDER` | Cliente | ¿Necesita API key? |
|---|---|---|
| `openai` | `OpenAIClient` (`AsyncOpenAI`) | Sí |
| `anthropic` | `AnthropicClient` (`AsyncAnthropic`) | Sí |
| `lmstudio` | `LMStudioClient` (modelo local) | No |
| `mock` (por defecto) | `MockClient` (respuesta simulada) | No |

## Instalación

Requiere Python 3.12. Desde esta carpeta, en PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

En Linux o macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Con [uv](https://docs.astral.sh/uv/): `uv venv --python 3.12` y `uv pip install -r requirements.txt`.

## Ejecución

```bash
python main.py
```

El script pregunta "¿Qué es la entropía?" en modo normal y después en streaming.

Para probar otro proveedor sin editar `.env` (PowerShell):

```powershell
$env:LLM_PROVIDER = "mock"; python main.py
```

Las variables del entorno tienen prioridad sobre las del `.env`; `Remove-Item Env:LLM_PROVIDER` vuelve al valor del archivo.

## Variables de entorno

| Variable | Para qué sirve | Valor por defecto |
|---|---|---|
| `LLM_PROVIDER` | `openai`, `anthropic`, `lmstudio` o `mock` | `mock` |
| `OPENAI_API_KEY` | Key de OpenAI | — |
| `OPENAI_MODEL` | Modelo de OpenAI | `gpt-6-luna` |
| `ANTHROPIC_API_KEY` | Key de Anthropic | — |
| `ANTHROPIC_MODEL` | Modelo de Anthropic | `claude-haiku-5-5` |
| `LMSTUDIO_BASE_URL` | Dirección del servidor de LM Studio | `http://localhost:1234/v1` |
| `LMSTUDIO_MODEL` | Identificador del modelo local | `qwen/qwen3.5-9b` |
| `LMSTUDIO_REASONING_EFFORT` | Razonamiento del modelo local: `none`, `low`, `medium`, `high` | `none` |

## Usar un modelo local con LM Studio

1. Descargar un modelo en LM Studio.
2. Iniciar el servidor local (pestaña *Developer*, o `lms server start`).
3. Poner `LLM_PROVIDER=lmstudio` y en `LMSTUDIO_MODEL` el identificador que muestra `lms ls`.

Los modelos con razonamiento (como Qwen) pueden tardar bastante y gastar `max_tokens` pensando
antes de responder. Por eso `LMSTUDIO_REASONING_EFFORT` vale `none` por defecto. Si lo activás,
usá un `max_tokens` alto.

## Uso desde código

```python
manager = AsyncLLMManager(model_config=ModelConfig(temperature=0.2, max_tokens=2000))
client = manager.create_client()  # según LLM_PROVIDER
messages = [ChatMessage(role="user", content="Hola")]

respuesta = await client.generate(messages)

async for fragmento in client.stream(messages):
    print(fragmento, end="", flush=True)

await client.aclose()
```

El manager toma la configuración de `config.py`, que carga el `.env` por su cuenta.

## Estructura

```
schemas.py           ChatMessage y ModelConfig (Pydantic)
config.py            Settings: lee el .env y las variables de entorno
manager.py           AsyncLLMManager (factory)
clients/base.py      BaseLLMClient (clase abstracta)
clients/*_client.py  Un archivo por proveedor
main.py              Script de validación
```

## Manejo de errores

- Ante errores de red, `429` (rate limit) y `5xx`, los SDK reintentan dos veces con espera creciente.
- Si el error persiste, `generate()` devuelve un texto que empieza con `[ERROR]` y `stream()`
  lo entrega como último fragmento. El programa no se corta.
- Si falta la API key del proveedor elegido, `AsyncLLMManager` lanza un `ValueError` con el
  nombre de la variable, y `main.py` lo muestra y termina.

## Particularidades

- `temperature` acepta de 0 a 2 en `ModelConfig`. `AnthropicClient` no la envía, porque la
  versión actual de la API de Anthropic rechaza ese parámetro.
