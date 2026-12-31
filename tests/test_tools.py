import unittest
from unittest import mock

from agent.tools import dispatch
from crm.client import Deal


class ToolDispatchTests(unittest.TestCase):
    def test_get_deal_status_found(self):
        result = dispatch("get_deal_status", {"company": "Acme"})
        self.assertTrue(result["found"])
        self.assertEqual(result["deals"][0]["company"], "Acme Corp")

    def test_get_deal_status_not_found(self):
        result = dispatch("get_deal_status", {"company": "Nonexistent Inc"})
        self.assertFalse(result["found"])

    def test_search_contacts(self):
        result = dispatch("search_contacts", {"query": "Blue Harbor"})
        self.assertEqual(len(result["contacts"]), 1)
        self.assertEqual(result["contacts"][0]["name"], "Tom Reyes")

    def test_create_lead_returns_id_and_is_findable(self):
        result = dispatch(
            "create_lead",
            {"name": "New Person", "company": "New Co", "email": "new@newco.example"},
        )
        self.assertTrue(result["lead_id"].startswith("LEAD-"))

        found = dispatch("search_contacts", {"query": "New Co"})
        self.assertTrue(any(c["name"] == "New Person" for c in found["contacts"]))

    def test_duplicate_lead_is_not_recreated(self):
        result = dispatch(
            "create_lead",
            {"name": "maria delgado", "company": "Acme Corp", "email": "sales@acmecorp.example"},
        )
        self.assertFalse(result["created"])
        self.assertEqual(result["existing_contact"]["id"], "C-1")

    def test_same_email_with_another_name_is_a_duplicate(self):
        result = dispatch(
            "create_lead",
            {"name": "Bob Jones", "company": "Acme Corp", "email": "MARIA@acmecorp.example"},
        )
        self.assertEqual(
            result["existing_contact"],
            {"id": "C-1", "name": "Maria Delgado", "company": "Acme Corp"},
        )

    def test_contact_details_are_only_returned_on_request(self):
        plain = dispatch("search_contacts", {"query": "Tom"})["contacts"][0]
        self.assertEqual(set(plain), {"name", "company"})
        full = dispatch("search_contacts", {"query": "Tom", "fields": ["email"]})["contacts"][0]
        self.assertEqual(full["email"], "tom@blueharbor.example")

    def test_company_matching(self):
        def deal(company):
            return Deal("1", "D", company, "Proposal", 1.0, None)

        for found, expected in [
            (["Acme Bakery", "Acme", "Acme"], {"found": True, "total": 2}),
            (["Acme Bakery", "Acme Corp"], {"ambiguous": True, "matching_companies": ["Acme Bakery", "Acme Corp"]}),
            (["Acme Corp"], {"found": True, "total": 1}),
        ]:
            with self.subTest(found=found):
                crm = mock.Mock(find_deals=lambda _: [deal(c) for c in found])
                with mock.patch("agent.tools._crm", crm):
                    result = dispatch("get_deal_status", {"company": "acme"})
                self.assertEqual({k: result.get(k) for k in expected}, expected)

    def test_invalid_input_is_rejected(self):
        for name, tool_input in [
            ("get_deal_status", {"company": ""}),
            ("search_contacts", {"query": "Tom", "fields": ["id"]}),
            ("create_lead", {"name": "A", "company": "B", "email": "nope"}),
            ("create_lead", {"name": "A", "email": "a@b.example"}),
        ]:
            with self.subTest(tool_input=tool_input), self.assertRaises(ValueError):
                dispatch(name, tool_input)


if __name__ == "__main__":
    unittest.main()
