"""
Local LLM client with Ollama compatibility and no API-key requirement.
"""
from dataclasses import dataclass
import json
import urllib.error
import urllib.request


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str | None = None
    used_fallback: bool = False
    error: str | None = None


class OllamaClient:
    def __init__(self, base_url="http://localhost:11434", model="llama3.1", timeout=5):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(self, prompt: str, system: str | None = None) -> LLMResponse:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if system:
            payload["system"] = system

        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            return LLMResponse(
                text=str(data.get("response", "")).strip(),
                provider="ollama",
                model=self.model,
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return LLMResponse(
                text="",
                provider="offline",
                model=self.model,
                used_fallback=True,
                error=str(exc),
            )
