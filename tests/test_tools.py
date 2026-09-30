import unittest

from agent.tools import dispatch


class ToolDispatchTests(unittest.TestCase):
    def test_get_deal_status_found(self):
        result = dispatch("get_deal_status", {"company": "Acme"})
        self.assertTrue(result["found"])
        self.assertEqual(result["deal"]["company"], "Acme Corp")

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


if __name__ == "__main__":
    unittest.main()
