from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any


ROLE_IDS = frozenset(
    {
        "functional_reviewer",
        "refactoring_reviewer",
        "documentation_reviewer",
        "requirements_reviewer",
        "test_reviewer",
        "__base__",
    }
)


class RemoteModelClient:
    """Small HTTP client for a PRGuard model service reached over an SSH tunnel."""

    def __init__(self, base_url: str, *, timeout: float | None = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout or float(os.getenv("PRGUARD_REMOTE_MODEL_TIMEOUT", "180"))
        if not self.base_url.startswith("http://127.0.0.1:") and not self.base_url.startswith(
            "http://localhost:"
        ):
            raise ValueError(
                "PRGUARD_REMOTE_MODEL_URL must use localhost; connect to the remote service with an SSH tunnel."
            )
        self.prguard_adapter_names = set(ROLE_IDS) - {"__base__"}
        self._token = os.getenv("PRGUARD_REMOTE_MODEL_TOKEN", "").strip()
        self._check_health()

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self._token}"} if self._token else {}),
            },
            method="GET" if data is None else "POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"PRGuard remote model request failed: {exc}") from exc
        if not isinstance(result, dict):
            raise RuntimeError("PRGuard remote model returned an invalid response.")
        if result.get("ok") is False:
            raise RuntimeError(str(result.get("error", "PRGuard remote model failed.")))
        return result

    def _check_health(self) -> None:
        result = self._request("/health")
        if result.get("status") != "ok":
            raise RuntimeError("PRGuard remote model service is not ready.")

    def generate_review(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        adapter_name: str | None = None,
        max_new_tokens: int = 180,
        deterministic: bool = False,
    ) -> str:
        role_id = adapter_name or "__base__"
        if role_id not in ROLE_IDS:
            raise KeyError(f"Unsupported PRGuard role: {role_id}")
        result = self._request(
            "/generate",
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "role_id": role_id,
                "max_new_tokens": max_new_tokens,
                "deterministic": deterministic,
            },
        )
        text = result.get("text")
        if not isinstance(text, str):
            raise RuntimeError("PRGuard remote model response did not contain text.")
        return text.strip()
