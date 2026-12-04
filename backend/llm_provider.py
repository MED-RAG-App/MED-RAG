"""Cross-platform LLM provider abstraction for MED-RAG.

Supports:
1. Google Gemini (via google-genai SDK with SDK retries disabled and AFC off
   so the pipeline controls retry/backoff once).
2. Optional local LLM providers (Ollama HTTP API or llama.cpp server / GGUF
   bindings) across Windows, macOS (Apple Silicon & Intel), and Linux.
3. Explicit fallback signal so callers can switch cleanly to evidence-only mode
   (MODE B) without hanging or fabricating clinical values.
"""

from dataclasses import dataclass
import json
import logging
import os
import platform
import urllib.error
import urllib.request

log = logging.getLogger("medrag.llm")


class ProviderUnavailableError(RuntimeError):
    """Raised when a configured LLM provider cannot serve a response."""


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raise ProviderUnavailableError(
            f"Local LLM HTTP {exc.code} from {url}"
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ProviderUnavailableError(
            f"Local LLM endpoint unavailable at {url}: {exc}"
        ) from exc


class OllamaProvider:
    """Local LLM via Ollama HTTP API (Windows, macOS, Linux)."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
    ):
        self.base_url = (
            base_url or os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        ).rstrip("/")
        self.model = (model if model is not None else os.getenv("OLLAMA_MODEL", "")).strip()
        self.timeout = timeout if timeout is not None else _env_float("LLM_TIMEOUT_SECONDS", 60.0)

    def is_configured(self) -> bool:
        return bool(self.model)

    def generate(self, system_instruction: str, contents: str) -> LLMResult:
        if not self.model:
            raise ProviderUnavailableError("OLLAMA_MODEL is not configured.")
        data = _post_json(
            f"{self.base_url}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0.0},
                "messages": [
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": contents},
                ],
            },
            timeout=self.timeout,
        )
        text = ((data.get("message") or {}).get("content") or "").strip()
        if not text:
            raise ProviderUnavailableError("Ollama returned an empty response.")
        return LLMResult(text=text, provider="ollama", model=self.model)


class LlamaCppProvider:
    """Local LLM via llama.cpp llama-server HTTP API or optional llama-cpp-python GGUF."""

    def __init__(
        self,
        server_url: str | None = None,
        model_path: str | None = None,
        timeout: float | None = None,
    ):
        self.server_url = (
            server_url if server_url is not None else os.getenv("LLAMACPP_SERVER_URL", "")
        ).strip().rstrip("/")
        self.model_path = (
            model_path if model_path is not None else os.getenv("LLAMACPP_MODEL_PATH", "")
        ).strip()
        self.timeout = timeout if timeout is not None else _env_float("LLM_TIMEOUT_SECONDS", 60.0)
        self._llama_instance = None

    def is_configured(self) -> bool:
        return bool(self.server_url or self.model_path)

    def generate(self, system_instruction: str, contents: str) -> LLMResult:
        if self.server_url:
            data = _post_json(
                f"{self.server_url}/v1/chat/completions",
                {
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": contents},
                    ],
                },
                timeout=self.timeout,
            )
            choices = data.get("choices") or []
            text = (
                ((choices[0].get("message") or {}).get("content") or "").strip()
                if choices
                else ""
            )
            if not text:
                raise ProviderUnavailableError("llama.cpp server returned an empty response.")
            return LLMResult(
                text=text,
                provider="llama_cpp",
                model=str(data.get("model") or "llama-server"),
            )

        if self.model_path:
            if not os.path.isfile(self.model_path):
                raise ProviderUnavailableError(
                    f"GGUF model file not found: {self.model_path}"
                )
            try:
                from llama_cpp import Llama  # type: ignore
            except ImportError as exc:
                raise ProviderUnavailableError(
                    "llama-cpp-python is not installed; install it or use LLAMACPP_SERVER_URL."
                ) from exc

            if self._llama_instance is None:
                n_ctx = int(os.getenv("LLAMACPP_N_CTX", "4096"))
                self._llama_instance = Llama(model_path=self.model_path, n_ctx=n_ctx, verbose=False)

            out = self._llama_instance.create_chat_completion(
                temperature=0.0,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": contents},
                ],
            )
            choices = out.get("choices") or []
            text = (
                ((choices[0].get("message") or {}).get("content") or "").strip()
                if choices
                else ""
            )
            if not text:
                raise ProviderUnavailableError("llama-cpp-python returned an empty response.")
            return LLMResult(
                text=text,
                provider="llama_cpp",
                model=os.path.basename(self.model_path),
            )

        raise ProviderUnavailableError(
            "Neither LLAMACPP_SERVER_URL nor LLAMACPP_MODEL_PATH is configured."
        )


def get_provider_status() -> dict:
    """Return non-secret cross-platform provider configuration metadata."""
    mode = os.getenv("LLM_PROVIDER", "auto").strip().lower() or "auto"
    ollama = OllamaProvider()
    llamacpp = LlamaCppProvider()
    return {
        "configured_mode": mode,
        "platform": platform.system(),
        "machine": platform.machine(),
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY")),
        "ollama_configured": ollama.is_configured(),
        "llama_cpp_configured": llamacpp.is_configured(),
        "evidence_only_fallback": True,
    }
