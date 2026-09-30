import os
import unittest

from agent.rag import Retriever

KNOWLEDGE_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge")


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = Retriever(KNOWLEDGE_DIR)

    def test_finds_refund_policy_for_refund_question(self):
        results = self.retriever.query("what is the refund policy for annual contracts?")
        self.assertTrue(results)
        self.assertEqual(results[0].source, "policy_refunds.md")

    def test_finds_deal_stages_for_stage_question(self):
        results = self.retriever.query("what does the Negotiation stage mean?")
        self.assertTrue(results)
        self.assertEqual(results[0].source, "deal_stages.md")

    def test_returns_nothing_below_min_score(self):
        results = self.retriever.query(
            "completely unrelated query about zebras", min_score=0.9
        )
        self.assertEqual(results, [])


if __name__ == "__main__":
    unittest.main()
