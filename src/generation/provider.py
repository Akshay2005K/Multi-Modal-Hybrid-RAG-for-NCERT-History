"""Small adapter for providers that accept text and PNG evidence."""
from base64 import b64encode
from dataclasses import dataclass
import logging
from time import perf_counter

import httpx

from src.config import Provider, Settings


log = logging.getLogger(__name__)


class ProviderRateLimitError(RuntimeError):
    """The configured answer provider declined a request due to its quota."""

    def __init__(self, retry_after_seconds: int | None = None):
        super().__init__("Model provider rate limit reached.")
        self.retry_after_seconds = retry_after_seconds

    @property
    def user_message(self) -> str:
        wait = f"Try again in about {self.retry_after_seconds} seconds." if self.retry_after_seconds else (
            "Try again later or check your provider quota."
        )
        return f"Answer generation is rate limited. {wait} Retrieved sources are shown below."


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None = None
    output_tokens: int | None = None


@dataclass(frozen=True)
class ImageEvidence:
    label: str
    data: bytes


class VisionClient:
    def __init__(self, settings: Settings, provider: Provider, model: str | None):
        self.settings, self.provider = settings, provider
        self.model = model or {
            "none": "", "openai": settings.openai_model,
            "gemini": settings.gemini_model, "ollama": settings.ollama_model,
        }[provider]

    def complete(self, instructions: str, prompt: str, images: list[ImageEvidence],
                 max_tokens: int) -> str:
        started = perf_counter()
        try:
            result = self._complete(instructions, prompt, images, max_tokens)
        except Exception as exc:
            response = getattr(exc, "response", None)
            status = (getattr(exc, "status_code", None) or getattr(exc, "code", None)
                      or getattr(response, "status_code", None))
            log.warning("model_request provider=%s model=%s latency_ms=%.0f status=%s error=%s",
                        self.provider, self.model, (perf_counter() - started) * 1000,
                        status, type(exc).__name__)
            if str(status) == "429":
                retry_after = getattr(response, "headers", {}).get("retry-after", "")
                seconds = int(retry_after) if retry_after.isdigit() else None
                raise ProviderRateLimitError(seconds) from None
            raise

        log.info("model_request provider=%s model=%s latency_ms=%.0f input_tokens=%s output_tokens=%s images=%d",
                 self.provider, self.model, (perf_counter() - started) * 1000,
                 result.input_tokens, result.output_tokens, len(images))
        return result.text

    def _complete(self, instructions: str, prompt: str, images: list[ImageEvidence],
                  max_tokens: int) -> Completion:
        s = self.settings
        if self.provider == "openai":
            from openai import OpenAI

            if not s.openai_api_key:
                raise ValueError("Set OPENAI_API_KEY to use OpenAI.")
            parts: list = [{"type": "text", "text": prompt}]
            for image in images:
                parts += [{"type": "text", "text": image.label}, {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + b64encode(image.data).decode("ascii")
                }}]
            with OpenAI(api_key=s.openai_api_key.get_secret_value(), timeout=s.request_timeout,
                        max_retries=2) as client:
                result = client.chat.completions.create(model=self.model, messages=[
                    {"role": "system", "content": instructions}, {"role": "user", "content": parts}
                ], max_completion_tokens=max_tokens)
                usage = result.usage
                return Completion((result.choices[0].message.content or "").strip(),
                                  getattr(usage, "prompt_tokens", None), getattr(usage, "completion_tokens", None))
        if self.provider == "gemini":
            from google import genai
            from google.genai import types

            if not s.gemini_api_key:
                raise ValueError("Set GEMINI_API_KEY to use Gemini.")
            parts = [types.Part.from_text(text=prompt)]
            for image in images:
                parts += [types.Part.from_text(text=image.label),
                          types.Part.from_bytes(data=image.data, mime_type="image/png")]
            with genai.Client(api_key=s.gemini_api_key.get_secret_value(),
                              http_options=types.HttpOptions(timeout=int(s.request_timeout * 1000))) as client:
                result = client.models.generate_content(
                    model=self.model, contents=parts,
                    config=types.GenerateContentConfig(system_instruction=instructions,
                                                       max_output_tokens=max_tokens))
                usage = result.usage_metadata
                output = getattr(usage, "candidates_token_count", None)
                thinking = getattr(usage, "thoughts_token_count", None)
                return Completion((result.text or "").strip(), getattr(usage, "prompt_token_count", None),
                                  (output or 0) + (thinking or 0) if output is not None or thinking is not None else None)
        if self.provider == "ollama":
            user: dict = {"role": "user", "content": prompt}
            if images:
                user["content"] += "\nAttached images, in order:\n" + "\n".join(image.label for image in images)
                user["images"] = [b64encode(image.data).decode("ascii") for image in images]
            messages = [{"role": "system", "content": instructions}, user]
            with httpx.Client(timeout=s.request_timeout) as client:
                result = client.post(f"{s.ollama_url.rstrip('/')}/api/chat", json={
                    "model": self.model, "messages": messages, "stream": False,
                    "options": {"num_predict": max_tokens},
                })
                result.raise_for_status()
                data = result.json()
                return Completion(data["message"]["content"].strip(), data.get("prompt_eval_count"),
                                  data.get("eval_count"))
        raise ValueError("Configure a model provider to call a VLM.")
