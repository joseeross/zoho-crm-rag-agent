import json
import os
import unittest
from unittest import mock

import requests

from crm.client import CRMError, CRMWriteUnknown, MockCRMClient, create_crm_client
from crm.zoho import MAX_PAGES, ZohoCRMClient, _safe_fragment

TOKEN = {"access_token": "tok", "api_domain": "https://www.zohoapis.com", "expires_in": 3600}
ENV = {"ZOHO_CLIENT_ID": "id", "ZOHO_CLIENT_SECRET": "sec", "ZOHO_REFRESH_TOKEN": "ref"}


def response(body, status=200):
    resp = requests.Response()
    resp.status_code = status
    resp._content = b"" if body is None else json.dumps(body).encode()
    return resp


def rows_found(*rows, more=False):
    return response({"data": list(rows), "info": {"count": len(rows), "more_records": more}})


class ZohoClientTests(unittest.TestCase):
    def setUp(self):
        self.client = ZohoCRMClient("id", "sec", "ref")
        patcher = mock.patch("requests.request")
        self.http = patcher.start()
        self.addCleanup(patcher.stop)

    def replies(self, *responses):
        self.http.side_effect = list(responses)

    def sent(self, call):
        return self.http.call_args_list[call].kwargs["json"]

    def test_deal_lookup(self):
        row = {
            "id": "9", "Deal_Name": "Site", "Stage": "Proposal", "Amount": 5.0,
            "Closing_Date": "2027-01-31", "Account_Name.Account_Name": "Acme Corp",
        }
        self.replies(response(TOKEN), rows_found(row), response(None, 204))
        self.assertEqual(self.client.find_deals("acme")[0].stage, "Proposal")
        self.assertEqual(self.client.find_deals("nobody"), [])
        self.assertEqual(self.http.call_count, 3)  # token is reused

    def test_credentials_are_not_in_the_url(self):
        self.replies(response(TOKEN), response(None, 204))
        self.client.find_deals("acme")
        self.assertNotIn("sec", self.http.call_args_list[0].args[1])

    def test_tokens_only_go_to_zoho(self):
        evil = {**TOKEN, "api_domain": "https://evil.example"}
        expired = response({"code": "INVALID_TOKEN"}, 401)
        for replies in ([response(evil)], [response(TOKEN), expired, response(evil)]):
            with self.subTest(calls=len(replies)):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.http.reset_mock()
                self.replies(*replies)
                with self.assertRaisesRegex(CRMError, "unexpected API address"):
                    self.client.find_deals("acme")
                self.assertFalse(any("evil" in c.args[1] for c in self.http.call_args_list))
        with self.assertRaisesRegex(CRMError, "ZOHO_ACCOUNTS_URL"):
            ZohoCRMClient("id", "sec", "ref", "https://evil.example")

    def test_redirects_are_not_followed(self):
        for replies in ([response({}, 307)], [response(TOKEN), response({}, 307)]):
            with self.subTest(calls=len(replies)):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.replies(*replies)
                with self.assertRaisesRegex(CRMError, "redirect"):
                    self.client.find_deals("acme")
        self.assertTrue(all(c.kwargs["allow_redirects"] is False for c in self.http.call_args_list))

    def test_full_name_and_apostrophe_are_matched_locally(self):
        rows = [
            {"id": "1", "First_Name": "Pat", "Last_Name": "O'Brien"},
            {"id": "2", "First_Name": "Kim", "Last_Name": "Brienne"},
        ]
        self.replies(response(TOKEN), rows_found(*rows))
        found = self.client.search_contacts("Pat O'Brien")
        self.assertEqual([c.id for c in found], ["1"])

    def test_user_text_cannot_break_out_of_the_query(self):
        self.assertEqual(_safe_fragment("x' or Stage is not null)"), "or Stage is not null")
        self.replies(response(TOKEN), response(None, 204))
        self.client.find_deals("x' or 'a'='a")
        self.assertEqual(self.sent(1)["select_query"].count("'"), 2)

    def test_all_pages_are_read(self):
        def page(n, more):
            return rows_found({"id": str(n), "Last_Name": "Ruiz"}, more=more)

        self.replies(response(TOKEN), page(1, True), page(2, False))
        self.assertEqual([c.id for c in self.client.search_contacts("ruiz")], ["1", "2"])
        self.assertTrue(self.sent(1)["select_query"].endswith(" limit 0, 200"))
        self.assertTrue(self.sent(2)["select_query"].endswith(" limit 200, 200"))

        self.replies(*[page(n, True) for n in range(MAX_PAGES)])
        with self.assertRaisesRegex(CRMError, "more specific"):
            self.client.search_contacts("ruiz")

    def test_inconsistent_pages_are_rejected(self):
        first = rows_found({"id": "1"}, more=True)
        for second in (rows_found({"id": "1"}), response(None, 204)):
            with self.subTest(status=second.status_code):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.http.reset_mock()
                self.replies(response(TOKEN), first, second)
                with self.assertRaisesRegex(CRMError, "changed while"):
                    self.client.find_deals("acme")
        self.assertIn("order by Modified_Time desc, id desc", self.sent(1)["select_query"])

    def test_incomplete_query_responses_are_rejected(self):
        row = {"id": "1"}
        for body in (
            {},
            {"data": [row]},
            {"data": [row], "info": {}},
            {"data": [row], "info": {"more_records": None}},
            {"info": {"more_records": False}},
            {"data": ["x"], "info": {"more_records": False}},
        ):
            with self.subTest(body=body):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.replies(response(TOKEN), response(body))
                with self.assertRaisesRegex(CRMError, "incomplete"):
                    self.client.find_deals("acme")

    def test_duplicate_check(self):
        lead = {"id": "7", "First_Name": "Ana", "Last_Name": "Ruiz", "Email": "ana@x.example", "Company": "X"}
        none, hit = response(None, 204), rows_found(lead)
        for name, email, replies in [
            ("Bob Jones", "ANA@X.example", [none, hit]),  # same email, found in Leads
            ("ana ruiz", "sales@x.example", [none, none, none, hit]),  # similar name
        ]:
            with self.subTest(name=name):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.replies(response(TOKEN), *replies)
                self.assertEqual(self.client.find_duplicate(name, email).id, "7")

    def test_email_with_apostrophe_stays_out_of_the_query(self):
        row = {"id": "3", "Last_Name": "O'Brien", "Email": "o'brien@x.example"}
        self.replies(response(TOKEN), rows_found(row))
        self.assertEqual(self.client.find_duplicate("Al Zed", "o'brien@x.example").id, "3")
        self.assertNotIn("brien", self.sent(1)["select_query"])

    def test_create_lead(self):
        ok = {"data": [{"code": "SUCCESS", "details": {"id": "55"}, "status": "success"}]}
        self.replies(response(TOKEN), response(ok, 201))
        self.assertEqual(self.client.create_lead("Ana Maria Ruiz", "X", "ana@x.example"), "55")
        record = self.sent(1)["data"][0]
        self.assertEqual((record["First_Name"], record["Last_Name"]), ("Ana Maria", "Ruiz"))
        self.assertEqual(self.sent(1)["trigger"], [])
        self.assertEqual(self.sent(1)["skip_feature_execution"], [{"name": "cadences"}])

    def test_unclear_write_outcome_is_flagged_and_never_repeated(self):
        for reply in (
            requests.ReadTimeout(),
            response({"code": "INTERNAL_ERROR"}, 500),
            response({}, 307),
            response(None, 204),
            response({}),
            response({"data": {}}),
            response({"data": []}),
            response({"data": ["x"]}),
            response({"data": [{"code": "SUCCESS"}]}),
            response({"message": "?"}, 400),
            response({"code": None}, 400),
            response({"code": ""}, 400),
            response({"code": "SUCCESS"}, 400),
            response({"data": [{"status": "error"}]}, 400),
            response({"data": [{"status": "error", "code": 7}]}, 400),
        ):
            with self.subTest(reply=getattr(reply, "content", reply)):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.http.reset_mock()
                self.replies(response(TOKEN), reply)
                with self.assertRaisesRegex(CRMWriteUnknown, "may have been created"):
                    self.client.create_lead("Ana", "X", "ana@x.example")
                with self.assertRaisesRegex(CRMError, "Not attempted"):
                    self.client.create_lead("Ana", "X", "ANA@x.example")
                self.assertEqual(self.http.call_count, 2)

    def test_interrupted_write_is_not_repeated(self):
        self.replies(response(TOKEN), KeyboardInterrupt())
        with self.assertRaises(KeyboardInterrupt):
            self.client.create_lead("Ana", "X", "ana@x.example")
        with self.assertRaisesRegex(CRMError, "Not attempted"):
            self.client.create_lead("Ana", "X", "ana@x.example")

    def test_rejected_lead_raises(self):
        bad = {"data": [{"code": "DUPLICATE_DATA", "message": "duplicate data", "status": "error"}]}
        self.replies(response(TOKEN), response(bad, 400))
        with self.assertRaisesRegex(CRMError, "DUPLICATE_DATA"):
            self.client.create_lead("Ana", "X", "ana@x.example")

        # A clear rejection can be retried.
        ok = {"data": [{"code": "SUCCESS", "details": {"id": "55"}, "status": "success"}]}
        self.replies(response(ok, 201))
        self.assertEqual(self.client.create_lead("Ana", "X", "ana@x.example"), "55")

    def test_expired_token_is_refreshed_once(self):
        expired = response({"code": "INVALID_TOKEN", "message": "invalid"}, 401)
        self.replies(response(TOKEN), expired, response(TOKEN), response(None, 204))
        self.assertEqual(self.client.find_deals("acme"), [])

    def test_failures_are_reported(self):
        denied = response({"code": "OAUTH_SCOPE_MISMATCH", "message": "scope"}, 401)
        for replies, message in [
            ([response({"error": "invalid_code"})], "invalid_code"),
            ([response(TOKEN), denied], "OAUTH_SCOPE_MISMATCH"),
            ([requests.ConnectionError("down")], "Could not reach Zoho"),
        ]:
            with self.subTest(message=message):
                self.client = ZohoCRMClient("id", "sec", "ref")
                self.replies(*replies)
                with self.assertRaisesRegex(CRMError, message):
                    self.client.find_deals("acme")


class ClientSelectionTests(unittest.TestCase):
    def test_environment_picks_the_client(self):
        with mock.patch.dict(os.environ, clear=True):
            self.assertIsInstance(create_crm_client(), MockCRMClient)
        with mock.patch.dict(os.environ, ENV, clear=True):
            self.assertIsInstance(create_crm_client(), ZohoCRMClient)
        with mock.patch.dict(os.environ, {"ZOHO_CLIENT_ID": "id"}, clear=True):
            with self.assertRaisesRegex(CRMError, "ZOHO_CLIENT_SECRET"):
                create_crm_client()


if __name__ == "__main__":
    unittest.main()
