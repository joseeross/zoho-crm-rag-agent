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
DEFAULT_MODEL = "claude-sonnet-5-6"


class ClaudeAPIError(RuntimeError):
    """A failed API call, with a message fit to show the user."""


def _is_valid(body: Any) -> bool:
    """Whether the response has the parts the agent loop reads."""
    if not isinstance(body, dict) or not isinstance(body.get("content"), list):
        return False
    required = {"text": {"text": str}, "tool_use": {"id": str, "name": str, "input": dict}}
    for block in body["content"]:
        if not isinstance(block, dict) or not isinstance(block.get("type"), str):
            return False
        fields = required.get(block["type"], {})
        if not all(isinstance(block.get(f), kind) for f, kind in fields.items()):
            return False
    has_tool_call = any(b["type"] == "tool_use" for b in body["content"])
    return has_tool_call or body.get("stop_reason") != "tool_use"


class ClaudeClient:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODEL

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    def messages_create(
        self,
        messages: list[dict[str, Any]],
        system: str,
        tools: list[dict[str, Any]],
        max_tokens: int = 8192,
    ) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")

        try:
            resp = requests.post(
                API_URL,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": self.model,
                    # Thinking is always on for this model and counts toward
                    # max_tokens, so leave headroom and keep effort low.
                    "max_tokens": max_tokens,
                    "output_config": {"effort": "low"},
                    "system": system,
                    "messages": messages,
                    "tools": tools,
                },
                timeout=120,
                allow_redirects=False,  # would resend the API key elsewhere
            )
        except requests.RequestException as exc:
            raise ClaudeAPIError(f"Could not reach the Claude API: {exc}") from exc

        if 300 <= resp.status_code < 400:
            raise ClaudeAPIError("The Claude API sent an unexpected redirect, which was not followed")
        if not resp.ok:
            try:
                detail = resp.json()["error"]["message"]
            except (ValueError, KeyError, TypeError):
                detail = resp.text[:200]
            raise ClaudeAPIError(f"Claude API error {resp.status_code}: {detail}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise ClaudeAPIError("The Claude API returned an unreadable response") from exc
        if not _is_valid(body):
            raise ClaudeAPIError("The Claude API returned an unexpected response")
        return body
