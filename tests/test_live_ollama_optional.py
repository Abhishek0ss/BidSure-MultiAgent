import os
import unittest

from agents.internal.evidence_verification import verify_page_content


@unittest.skipUnless(
    os.environ.get("RUN_LIVE_OLLAMA") == "1",
    "Optional live Ollama smoke test; set RUN_LIVE_OLLAMA=1 to execute.",
)
class TestLiveOllamaOptional(unittest.TestCase):
    def test_live_verify_page_content_pan(self):
        res = verify_page_content(
            "Permanent Account Number ABCDE1234F Income Tax Department Govt of India Name: Acme Ltd",
            "PAN Card",
        )
        self.assertEqual(res["status"], "verified")
        self.assertGreaterEqual(res["confidence_percentage"], 75)


if __name__ == "__main__":
    unittest.main()
