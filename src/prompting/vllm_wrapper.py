"""
vLLM wrapper for DiRoEx training pipeline.

Adapted from explain-like-robot/LLM_utils/vllm_wrapper.py with
simplifications for the training use case (no tool calling, no
domain-specific cleaning).
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

try:
    import httpx
except ModuleNotFoundError:
    httpx = None


class VLLMWrapper:
    """Wrapper around a vLLM compatible server."""

    def __init__(self, model_name: str, max_tokens: int = 2048):
        if httpx is None:
            raise ModuleNotFoundError("Missing required package: httpx")

        self.model = model_name
        self.base_url = os.environ.get(
            "VLLM_BASE_URL", "http://127.0.0.1:18000"
        ).rstrip("/")
        self.api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        self.client_timeout = float(
            os.environ.get("VLLM_CLIENT_TIMEOUT", "300")
        )
        self.max_retries = int(os.environ.get("VLLM_MAX_RETRIES", "5"))
        self.max_tokens = max_tokens

    @staticmethod
    def _approx_tokens(text: str) -> int:
        """Rough char/2 token estimate."""
        return max(1, len(text) // 2)

    def _truncate_for_context(
        self, messages: List[Dict[str, str]], max_ctx: int
    ) -> List[Dict[str, str]]:
        """Trim user content to fit within max_ctx tokens."""
        if not messages:
            return messages
        sys_content = messages[0].get("content", "")
        user_content = messages[1].get("content", "") if len(messages) > 1 else ""
        sys_tokens = self._approx_tokens(sys_content)
        max_user_chars = max(1, (max_ctx - sys_tokens - 256)) * 2
        if len(user_content) > max_user_chars:
            user_content = user_content[-max_user_chars:]
        trimmed = [{"role": "system", "content": sys_content}]
        if len(messages) > 1:
            trimmed.append({"role": "user", "content": user_content})
        return trimmed

    def _check_server(self, timeout_s: float = 3.0) -> None:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        try:
            with httpx.Client(timeout=timeout_s) as client:
                client.get(f"{self.base_url}/v1/models", headers=headers)
        except Exception:
            raise ConnectionError(f"vLLM not reachable at {self.base_url}")

    def _chat_once(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2048,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
            "top_p": 0.9,
            "max_tokens": max_tokens,
        }
        with httpx.Client(timeout=self.client_timeout) as client:
            resp = client.post(
                f"{self.base_url}/v1/chat/completions",
                headers=headers,
                json=payload,
            )
            if resp.status_code >= 400:
                raise httpx.HTTPStatusError(
                    f"vLLM HTTP {resp.status_code}: {resp.text.strip()}",
                    request=resp.request,
                    response=resp,
                )
            data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            text_parts = [
                p.get("text", "")
                for p in content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            return "\n".join(t for t in text_parts if t).strip()
        return str(content).strip()

    def _strip_think_tags(self, text: str) -> str:
        """Remove <think>...</think> reasoning blocks from output."""
        cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"<think>.*", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
        cleaned = re.sub(r"</?think[^>]*>", "", cleaned, flags=re.IGNORECASE)
        return cleaned.strip()

    def run(
        self,
        system: str,
        user: str,
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Send a chat request with retry and context-length fallback.

        Args:
            system: System prompt content.
            user: User prompt content.
            temperature: Sampling temperature.
            max_tokens: Override max generation tokens.

        Returns:
            Generated text with think tags stripped.
        """
        tokens = max_tokens or self.max_tokens
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        last_err = None
        current_messages = messages
        current_tokens = tokens

        for attempt in range(1, self.max_retries + 1):
            try:
                self._check_server(timeout_s=3.0)
                raw = self._chat_once(
                    current_messages,
                    temperature=temperature,
                    max_tokens=current_tokens,
                )
                return self._strip_think_tags(raw)
            except Exception as e:
                last_err = e
                msg = str(e)
                m = re.search(r"maximum context length is (\d+) tokens", msg)
                if m:
                    max_ctx = int(m.group(1))
                    current_messages = self._truncate_for_context(
                        current_messages, max_ctx
                    )
                    est_input = sum(
                        self._approx_tokens(m.get("content", ""))
                        for m in current_messages
                    )
                    current_tokens = min(
                        current_tokens, max(16, max_ctx - est_input - 8)
                    )
                backoff = min(2 * attempt, 10)
                print(
                    f"[VLLMWrapper] Attempt {attempt}/{self.max_retries} "
                    f"failed: {e}. Retrying in {backoff}s..."
                )
                time.sleep(backoff)

        raise last_err
