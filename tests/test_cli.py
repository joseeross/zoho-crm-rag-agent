import copy
import os
import unittest
from unittest import mock

import requests

from agent.claude_client import ClaudeAPIError, ClaudeClient
from agent.cli import main, run_live_turn, run_offline_turn
from agent.rag import Retriever
from agent.tools import dispatch
from crm.client import CRMWriteUnknown, MockCRMClient

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


class FakeClient:
    """Replays canned API responses and records what was sent."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def messages_create(self, **kwargs):
        self.calls.append(copy.deepcopy(kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def text(value):
    return {"stop_reason": "end_turn", "content": [{"type": "text", "text": value}]}


def leads(*names):
    """Claude asking to create several leads at once."""
    return {
        "stop_reason": "tool_use",
        "content": [
            {
                "type": "tool_use",
                "id": name,
                "name": "create_lead",
                "input": {"name": name, "company": name, "email": f"{name}@{name}.example"},
            }
            for name in names
        ],
    }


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

    def test_writes_survive_a_failed_turn(self):
        lead = {"name": "Ivy Moss", "company": "Moss", "email": "ivy@moss.example"}
        refusal = {"stop_reason": "refusal", "content": []}
        for failure in (ClaudeAPIError("down"), refusal):
            with self.subTest(failure=failure), mock.patch("agent.tools._crm", MockCRMClient()):
                history = []
                client = FakeClient(tool_use("create_lead", lead), failure, text("yes"))
                reply = run_live_turn(client, self.retriever, "add Ivy", history)
                self.assertIn("Created lead LEAD-", reply)
                run_live_turn(client, self.retriever, "did it work?", history)
                self.assertIn("Created lead LEAD-", client.calls[2]["messages"][1]["content"])

    def test_unconfirmed_write_is_reported(self):
        lead = {"name": "Ivy Moss", "company": "Moss", "email": "ivy@moss.example"}
        crm = MockCRMClient()
        crm.create_lead = mock.Mock(side_effect=CRMWriteUnknown("Timed out"))
        with mock.patch("agent.tools._crm", crm):
            client = FakeClient(tool_use("create_lead", lead), ClaudeAPIError("down"))
            self.assertIn("not confirmed", run_live_turn(client, self.retriever, "add Ivy", []))

    def test_writes_are_shown_whatever_claude_says(self):
        with mock.patch("agent.tools._crm", MockCRMClient()):
            client = FakeClient(leads("ivy"), text("No lead was created."))
            self.assertIn("Created lead LEAD-", run_live_turn(client, self.retriever, "add"))

        crm = MockCRMClient()
        crm.create_lead = mock.Mock(side_effect=CRMWriteUnknown("Timed out"))
        with mock.patch("agent.tools._crm", crm):
            client = FakeClient(leads("ivy"), text("All done!"))
            self.assertIn("not confirmed", run_live_turn(client, self.retriever, "add"))

    def test_no_more_writes_after_an_uncertain_one(self):
        crm = MockCRMClient()
        crm.create_lead = mock.Mock(side_effect=CRMWriteUnknown("Timed out"))
        confirm = mock.Mock(return_value=True)
        with mock.patch("agent.tools._crm", crm):
            client = FakeClient(leads("ivy", "bo"), leads("ivy"), text("ok"))
            run_live_turn(client, self.retriever, "add", confirm=confirm)
        self.assertEqual(crm.create_lead.call_count, 1)
        self.assertEqual(confirm.call_count, 1)

    def test_writes_survive_interruptions_and_unexpected_errors(self):
        for confirm, after in [
            (mock.Mock(side_effect=[True, EOFError]), None),
            (mock.Mock(side_effect=[True, KeyboardInterrupt]), None),
            (mock.Mock(return_value=True), KeyError("type")),
        ]:
            with self.subTest(after=after), mock.patch("agent.tools._crm", MockCRMClient()):
                history = []
                client = FakeClient(leads("ivy", "bo"), after)
                reply = run_live_turn(client, self.retriever, "add", history, confirm)
                self.assertIn("for ivy.", reply)
                self.assertIn("for ivy.", history[-1]["content"])

    def test_interrupted_write_is_reported(self):
        crm = MockCRMClient()
        crm.create_lead = mock.Mock(side_effect=KeyboardInterrupt)
        history = []
        with mock.patch("agent.tools._crm", crm):
            reply = run_live_turn(FakeClient(leads("ivy")), self.retriever, "add", history)
        self.assertIn("not confirmed", reply)
        self.assertIn("not confirmed", history[-1]["content"])

    def test_failure_without_writes_leaves_history_untouched(self):
        history = []
        with self.assertRaises(ClaudeAPIError):
            run_live_turn(FakeClient(ClaudeAPIError("down")), self.retriever, "hi", history)
        self.assertEqual(history, [])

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

    def test_redirects_are_not_followed(self):
        resp = requests.Response()
        resp.status_code = 307
        resp._content = b"{}"
        with mock.patch("requests.post", return_value=resp) as post:
            with self.assertRaisesRegex(ClaudeAPIError, "redirect"):
                self.call()
        self.assertIs(post.call_args.kwargs["allow_redirects"], False)

    def test_api_error_message_is_surfaced(self):
        resp = requests.Response()
        resp.status_code = 404
        resp._content = b'{"error": {"message": "model: not found"}}'
        with mock.patch("requests.post", return_value=resp):
            with self.assertRaisesRegex(ClaudeAPIError, "model: not found"):
                self.call()


    def test_unreadable_success_response_is_wrapped(self):
        for body in (
            b"<html>",
            b"[]",
            b"{}",
            b'{"content": ["x"]}',
            b'{"content": [{"type": "text"}]}',
            b'{"content": [{"type": "tool_use", "id": "1", "name": "n"}]}',
            b'{"content": [], "stop_reason": "tool_use"}',
        ):
            resp = requests.Response()
            resp.status_code = 200
            resp._content = body
            with self.subTest(body=body), mock.patch("requests.post", return_value=resp):
                with self.assertRaises(ClaudeAPIError):
                    self.call()


class MainTests(unittest.TestCase):
    def test_sample_policies_are_not_used_with_a_real_crm(self):
        zoho = {k: "x" for k in ("ZOHO_CLIENT_ID", "ZOHO_CLIENT_SECRET", "ZOHO_REFRESH_TOKEN")}
        for env, loads in [({}, True), (zoho, False), ({**zoho, "KNOWLEDGE_DIR": KNOWLEDGE_DIR}, True)]:
            env = {"ANTHROPIC_API_KEY": "k", **env}
            with (
                self.subTest(env=sorted(env)),
                mock.patch.dict(os.environ, env, clear=True),
                mock.patch("builtins.input", side_effect=["refund policy?", EOFError]),
                mock.patch("builtins.print"),
                mock.patch("agent.cli.use_crm"),
                mock.patch("agent.cli.run_live_turn", return_value="ok") as turn,
            ):
                self.assertIsNone(main())
                self.assertEqual(turn.call_args.args[1] is not None, loads)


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
