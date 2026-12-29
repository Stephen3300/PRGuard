"""Loopback-only inference service for a GPU-hosted PRGuard model.

Run this process on remote and reach it through SSH local port forwarding. Model
weights and adapters stay on remote; the service never exposes file paths.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from prguard.local_model import generate_review, load_local_model  # noqa: E402
from prguard.roles import ROLES  # noqa: E402


ROLE_IDS = {role.role_id for role in ROLES}
ROLE_IDS.add("__base__")
MAX_BODY_BYTES = 256 * 1024
MAX_PROMPT_CHARS = 100_000
MODEL_LOCK = threading.Lock()
TOKEN = os.getenv("PRGUARD_REMOTE_MODEL_TOKEN", "").strip()


def load_model() -> tuple[Any, Any]:
    base = os.getenv("PRGUARD_BASE_MODEL", "").strip()
    adapters = os.getenv("PRGUARD_ADAPTER", "").strip()
    if not base or not adapters:
        raise RuntimeError("Set PRGUARD_BASE_MODEL and PRGUARD_ADAPTER before starting the service.")
    legacy_roles = tuple(
        item.strip()
        for item in os.getenv("PRGUARD_LEGACY_ROLE_IDS", "").split(",")
        if item.strip()
    )
    # A shared .env may contain the desktop client's URL. Do not let the server
    # accidentally connect back to itself instead of loading its local weights.
    previous_remote_url = os.environ.pop("PRGUARD_REMOTE_MODEL_URL", None)
    try:
        return load_local_model(
            base,
            adapters,
            legacy_adapter_root=os.getenv("PRGUARD_FALLBACK_ADAPTER") or None,
            legacy_role_ids=legacy_roles,
        )
    finally:
        if previous_remote_url is not None:
            os.environ["PRGUARD_REMOTE_MODEL_URL"] = previous_remote_url


TOKENIZER, MODEL = load_model()


class Handler(BaseHTTPRequestHandler):
    server_version = "PRGuardModel/1"

    def log_message(self, format: str, *args: object) -> None:
        # Avoid writing prompt/code contents into server logs.
        return

    def _authorized(self) -> bool:
        if not TOKEN:
            return True
        return self.headers.get("Authorization", "") == f"Bearer {TOKEN}"

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send(401, {"ok": False, "error": "Unauthorized"})
            return
        if self.path != "/health":
            self._send(404, {"ok": False, "error": "Not found"})
            return
        self._send(200, {"ok": True, "status": "ok", "roles": sorted(ROLE_IDS)})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._send(401, {"ok": False, "error": "Unauthorized"})
            return
        if self.path != "/generate":
            self._send(404, {"ok": False, "error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("Request body must be between 1 byte and 256 KiB.")
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            system_prompt = payload.get("system_prompt")
            user_prompt = payload.get("user_prompt")
            role_id = payload.get("role_id", "__base__")
            max_new_tokens = int(payload.get("max_new_tokens", 180))
            deterministic = bool(payload.get("deterministic", False))
            if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
                raise ValueError("system_prompt and user_prompt must be strings.")
            if len(system_prompt) + len(user_prompt) > MAX_PROMPT_CHARS:
                raise ValueError("Prompt is too long.")
            if role_id not in ROLE_IDS:
                raise ValueError("Unsupported role_id.")
            if not 1 <= max_new_tokens <= 512:
                raise ValueError("max_new_tokens must be between 1 and 512.")
        except (ValueError, TypeError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._send(400, {"ok": False, "error": str(exc)})
            return

        try:
            with MODEL_LOCK:
                result = generate_review(
                    TOKENIZER,
                    MODEL,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    adapter_name=role_id,
                    max_new_tokens=max_new_tokens,
                    deterministic=deterministic,
                )
            self._send(200, {"ok": True, "text": result})
        except Exception:
            # Do not leak server paths, prompt contents, or model internals.
            self._send(500, {"ok": False, "error": "Model generation failed; inspect server logs."})


def main() -> None:
    host = os.getenv("PRGUARD_REMOTE_MODEL_HOST", "127.0.0.1").strip()
    if host != "127.0.0.1":
        raise RuntimeError("The model API must bind to 127.0.0.1 and be reached through SSH forwarding.")
    port = int(os.getenv("PRGUARD_REMOTE_MODEL_PORT", "8787"))
    if not 1 <= port <= 65535:
        raise RuntimeError("PRGUARD_REMOTE_MODEL_PORT must be a valid TCP port.")
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"PRGuard model API ready on {host}:{port}; model files remain on this host.", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
