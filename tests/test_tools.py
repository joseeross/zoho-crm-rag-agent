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

    def test_duplicate_lead_is_not_recreated(self):
        result = dispatch(
            "create_lead",
            {"name": "maria delgado", "company": "Acme Corp", "email": "sales@acmecorp.example"},
        )
        self.assertFalse(result["created"])
        self.assertEqual(result["existing_contact"]["id"], "C-1")

    def test_invalid_input_is_rejected(self):
        for name, tool_input in [
            ("get_deal_status", {"company": ""}),
            ("create_lead", {"name": "A", "company": "B", "email": "nope"}),
            ("create_lead", {"name": "A", "email": "a@b.example"}),
        ]:
            with self.subTest(tool_input=tool_input), self.assertRaises(ValueError):
                dispatch(name, tool_input)


if __name__ == "__main__":
    unittest.main()
