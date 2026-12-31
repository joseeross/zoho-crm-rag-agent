"""Checks that the sandbox kit fails when it should and protects the keys."""
import contextlib
import io
import os
import sys
import unittest
import warnings
from getpass import GetPassWarning
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sandbox"))

import sandbox_test as kit  # noqa: E402
from crm.client import Contact, Deal  # noqa: E402

READY = {"stop_reason": "end_turn", "content": [{"type": "text", "text": "READY"}]}


def bulk_contacts():
    rows = sorted(kit.imported_contacts("Bulk Test Co"))
    return [Contact(str(i), name, company, email, "") for i, (name, email, company) in enumerate(rows)]


def fake_crm(deal_name="Website Redesign", bulk=None):
    corp = Deal("1", deal_name, "Acme Corp", "Qualification", 18400.0, "2027-03-15")
    bakery = Deal("2", "Online Ordering", "Acme Bakery", "Qualification", 6200.0, "2027-04-10")
    tom = Contact("t", "Tom Reyes", "Blue Harbor Logistics", "tom.reyes@blueharbor.example", "")
    maria = Contact("m", "Maria Delgado", "Acme Corp", "maria.delgado@acmecorp.example", "")
    return mock.Mock(
        find_deals=lambda q: [corp] if q == "Acme Corp" else [corp, bakery],
        search_contacts=lambda q: [tom] if q == "Tom Reyes" else (bulk or bulk_contacts()),
        find_duplicate=lambda name, email: maria,
    )


class SandboxKitTests(unittest.TestCase):
    def run_main(self, crm, claude=READY, api_domain=kit.API_DOMAIN, env=None):
        """Runs the kit; returns (output, whether the agent opened, exchange call, env)."""
        reply = mock.Mock(json=lambda: {"refresh_token": "SECRET-r", "api_domain": api_domain})
        out = io.StringIO()
        with (
            mock.patch.dict(os.environ, env or {}, clear=True),
            mock.patch.object(kit, "getpass", return_value="SECRET-k"),
            mock.patch.object(kit.requests, "post", return_value=reply) as post,
            mock.patch.object(kit.ZohoCRMClient, "from_env", return_value=crm),
            mock.patch.object(kit.ClaudeClient, "messages_create", return_value=claude),
            mock.patch("agent.tools._crm", crm),
            mock.patch.object(kit, "use_crm"),
            mock.patch.object(kit.cli, "main", return_value=None) as agent,
            contextlib.redirect_stdout(out),
        ):
            with self.assertRaises(SystemExit) as stop:
                kit.main()
            seen_env = dict(os.environ)
        return f"{out.getvalue()}{stop.exception.code}", agent.called, post.call_args, seen_env

    def test_agent_opens_only_when_everything_passes(self):
        output, opened, _, _ = self.run_main(fake_crm())
        self.assertTrue(opened, output)
        self.assertEqual(output.count("[PASS]"), 6)
        self.assertNotIn("SECRET", output)

    def test_wrong_results_fail_and_keep_the_agent_closed(self):
        wrong_people = [Contact(str(i), f"X {i}", "Bulk Test Co", f"{i}@x.example", "") for i in range(205)]
        crash = fake_crm()
        crash.find_duplicate = mock.Mock(side_effect=KeyError("id"))
        for label, crm, claude in [
            ("wrong deal", fake_crm(deal_name="Another Deal"), READY),
            ("wrong contacts", fake_crm(bulk=wrong_people), READY),
            ("missing contact", fake_crm(bulk=bulk_contacts()[1:]), READY),
            ("crashing check", crash, READY),
            ("Claude refusal", fake_crm(), {"stop_reason": "refusal", "content": []}),
            ("empty reply", fake_crm(), {"stop_reason": "end_turn", "content": []}),
        ]:
            with self.subTest(label):
                output, opened, _, _ = self.run_main(crm, claude)
                self.assertFalse(opened)
                self.assertEqual(output.count("[FAIL]"), 1, output)

    def test_keys_only_go_to_the_fixed_zoho_address(self):
        _, _, call, env = self.run_main(fake_crm(), env={"ZOHO_ACCOUNTS_URL": "https://evil.example"})
        self.assertEqual(call.args[0], "https://accounts.zoho.com/oauth/v2/token")
        self.assertFalse(call.kwargs["allow_redirects"])
        self.assertEqual(env["ZOHO_ACCOUNTS_URL"], kit.ACCOUNTS_URL)

        output, opened, _, _ = self.run_main(fake_crm(), api_domain="https://evil.example")
        self.assertFalse(opened)
        self.assertNotIn("PASS", output)

    def test_stops_if_typing_cannot_be_hidden(self):
        def visible(_):
            warnings.warn("echo", GetPassWarning)
            return "SECRET-k"

        with mock.patch.object(kit, "getpass", visible), self.assertRaisesRegex(SystemExit, "cannot hide"):
            kit.secret("Key")


if __name__ == "__main__":
    unittest.main()
