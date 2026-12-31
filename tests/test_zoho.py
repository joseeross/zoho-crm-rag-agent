import json
import os
import unittest
from unittest import mock

import requests

from crm.client import CRMError, MockCRMClient, create_crm_client
from crm.zoho import ZohoCRMClient, _safe_fragment

TOKEN = {"access_token": "tok", "api_domain": "https://www.zohoapis.com", "expires_in": 3600}
ENV = {"ZOHO_CLIENT_ID": "id", "ZOHO_CLIENT_SECRET": "sec", "ZOHO_REFRESH_TOKEN": "ref"}


def response(body, status=200):
    resp = requests.Response()
    resp.status_code = status
    resp._content = b"" if body is None else json.dumps(body).encode()
    return resp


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
        self.replies(response(TOKEN), response({"data": [row]}), response(None, 204))
        self.assertEqual(self.client.get_deal_status("acme").stage, "Proposal")
        self.assertIsNone(self.client.get_deal_status("nobody"))
        self.assertEqual(self.http.call_count, 3)  # token is reused

    def test_credentials_are_not_in_the_url(self):
        self.replies(response(TOKEN), response(None, 204))
        self.client.get_deal_status("acme")
        self.assertNotIn("sec", self.http.call_args_list[0].args[1])

    def test_full_name_and_apostrophe_are_matched_locally(self):
        rows = [
            {"id": "1", "First_Name": "Pat", "Last_Name": "O'Brien"},
            {"id": "2", "First_Name": "Kim", "Last_Name": "Brienne"},
        ]
        self.replies(response(TOKEN), response({"data": rows}))
        found = self.client.search_contacts("Pat O'Brien")
        self.assertEqual([c.id for c in found], ["1"])

    def test_user_text_cannot_break_out_of_the_query(self):
        self.assertEqual(_safe_fragment("x' or Stage is not null)"), "or Stage is not null")
        self.replies(response(TOKEN), response(None, 204))
        self.client.get_deal_status("x' or 'a'='a")
        self.assertEqual(self.sent(1)["select_query"].count("'"), 2)

    def test_duplicate_check_covers_leads(self):
        lead = {"id": "7", "First_Name": "Ana", "Last_Name": "Ruiz", "Email": "ana@x.example", "Company": "X"}
        self.replies(response(TOKEN), response(None, 204), response({"data": [lead]}))
        self.assertEqual(self.client.find_duplicate("ana ruiz", "sales@x.example").id, "7")

    def test_create_lead(self):
        ok = {"data": [{"code": "SUCCESS", "details": {"id": "55"}, "status": "success"}]}
        self.replies(response(TOKEN), response(ok, 201))
        self.assertEqual(self.client.create_lead("Ana Maria Ruiz", "X", "ana@x.example"), "55")
        record = self.sent(1)["data"][0]
        self.assertEqual((record["First_Name"], record["Last_Name"]), ("Ana Maria", "Ruiz"))

    def test_rejected_lead_raises(self):
        bad = {"data": [{"code": "DUPLICATE_DATA", "message": "duplicate data", "status": "error"}]}
        self.replies(response(TOKEN), response(bad, 400))
        with self.assertRaisesRegex(CRMError, "DUPLICATE_DATA"):
            self.client.create_lead("Ana", "X", "ana@x.example")

    def test_expired_token_is_refreshed_once(self):
        expired = response({"code": "INVALID_TOKEN", "message": "invalid"}, 401)
        self.replies(response(TOKEN), expired, response(TOKEN), response(None, 204))
        self.assertIsNone(self.client.get_deal_status("acme"))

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
                    self.client.get_deal_status("acme")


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
