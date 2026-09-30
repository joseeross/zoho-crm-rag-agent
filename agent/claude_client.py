"""Thin wrapper around the Anthropic Messages API (raw HTTP, no SDK).

Written against requests directly rather than the `anthropic` package so
the tool-use request/response shape is explicit and inspectable end to end
-- useful for a portfolio piece meant to demonstrate understanding of the
protocol, not just calling a library.
"""
from __future__ import annotations

import os
from typing import Any

import requests

API_URL = "https://api.anthropic.com/v1/messages"
MODEL = "claude-sonnet-4-5"


class ClaudeClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def messages_create(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]],
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")

        resp = requests.post(
            API_URL,
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": MODEL,
                "max_tokens": max_tokens,
                "system": system,
                "messages": messages,
                "tools": tools,
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()
