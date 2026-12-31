import copy
import os
import unittest
from unittest import mock

import requests

from agent.claude_client import ClaudeAPIError, ClaudeClient
from agent.cli import run_live_turn, run_offline_turn
from agent.rag import Retriever
from agent.tools import dispatch

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


class FakeClient:
    """Replays canned API responses and records what was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def messages_create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)


def text(value):
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": value}]}


def tool_use(name, tool_input):
    return {
        "stop_reason": "tool_use",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "tool_use", "id": "t1", "name": name, "input": tool_input},
        ],
    }


class LiveTurnTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(KNOWLEDGE_DIR)

    def test_tool_result_and_thinking_block_are_sent_back(self):
        first = tool_use("get_deal_status", {"company": "Acme"})
        client = FakeClient(first, text("Negotiation"))
        self.assertEqual(run_live_turn(client, self.retriever, "Acme deal?"), "Negotiation")
        sent = client.calls[1]["messages"]
        self.assertEqual(sent[-2]["content"], first["content"])
        self.assertIn('"found": true', sent[-1]["content"][0]["content"])

    def test_bad_tool_calls_are_reported_to_claude(self):
        for name, tool_input in [("get_deal_status", {}), ("no_such_tool", {})]:
            with self.subTest(name=name):
                client = FakeClient(tool_use(name, tool_input), text("ok"))
                self.assertEqual(run_live_turn(client, self.retriever, "hi"), "ok")
                self.assertTrue(client.calls[1]["messages"][-1]["content"][0]["is_error"])

    def test_declined_lead_is_not_created(self):
        lead = {"name": "Zed Quill", "company": "Quill", "email": "zed@quill.example"}
        client = FakeClient(tool_use("create_lead", lead), text("ok"))
        run_live_turn(client, self.retriever, "add Zed", confirm=lambda _: False)
        self.assertIn("declined", client.calls[1]["messages"][-1]["content"][0]["content"])
        self.assertEqual(dispatch("search_contacts", {"query": "Zed"})["contacts"], [])

    def test_history_carries_over_and_system_prompt_is_stable(self):
        client = FakeClient(text("one"), text("two"))
        history = []
        run_live_turn(client, self.retriever, "refund policy?", history)
        run_live_turn(client, self.retriever, "and monthly contracts?", history)
        self.assertEqual(len(client.calls[1]["messages"]), 3)
        self.assertEqual(client.calls[0]["system"], client.calls[1]["system"])

    def test_refusal_and_empty_answer_leave_history_untouched(self):
        for reason in ("refusal", "max_tokens"):
            history = []
            client = FakeClient({"stop_reason": reason, "content": []})
            self.assertTrue(run_live_turn(client, self.retriever, "hi", history))
            self.assertEqual(history, [])


class ClaudeClientTests(unittest.TestCase):
    def call(self):
        return ClaudeClient("key").messages_create(messages=[], system="", tools=[])

    def test_network_failure_is_wrapped(self):
        with mock.patch("requests.post", side_effect=requests.ConnectionError("down")):
            with self.assertRaises(ClaudeAPIError):
                self.call()

    def test_api_error_message_is_surfaced(self):
        resp = requests.Response()
        resp.status_code = 404
        resp._content = b'{"error": {"message": "model: not found"}}'
        with mock.patch("requests.post", return_value=resp):
            with self.assertRaisesRegex(ClaudeAPIError, "model: not found"):
                self.call()


class OfflineTurnTests(unittest.TestCase):
    def test_answers(self):
        retriever = Retriever(KNOWLEDGE_DIR)
        for question, expected in [
            ("what's the status of the Acme deal?", "Negotiation"),
            ("who is the contact at Blue Harbor?", "Tom Reyes"),
            ("what do the deal stages mean?", "Closed Lost"),
            ("what's our refund policy on annual contracts?", "first 30 days"),
            ("can monthly contracts be cancelled?", "cancelled at any time"),
            ("tell me about zebras", "don't have a tool"),
        ]:
            with self.subTest(question=question):
                self.assertIn(expected, run_offline_turn(retriever, question))


if __name__ == "__main__":
    unittest.main()
