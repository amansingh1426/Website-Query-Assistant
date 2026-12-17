import unittest
from unittest.mock import patch
from src.web_source import destination
from evaluate import score


class RetrievalTest(unittest.TestCase):
    def test_policy(self):
        for url in ["file:///page", "http://example.org", "https://user@example.org"]:
            with self.assertRaises(ValueError):
                destination(url)

    @patch("src.web_source.socket.getaddrinfo")
    def test_mixed_dns(self, resolve):
        resolve.return_value = [(0, 0, 0, "", (ip, 443)) for ip in ["1.1.1.1", "::1"]]
        with self.assertRaises(ValueError):
            destination("https://example.org")

    def test_cutoff_and_duplicates(self):
        result = score([{"relevant": [1, 2], "retrieved": [0, 1, 1, 3, 2]}])
        self.assertEqual(result, {"recall@4": 0.5, "mrr@4": 0.5})
