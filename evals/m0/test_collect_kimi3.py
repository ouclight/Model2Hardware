"""Offline safety tests for the M0 evidence collector (stdlib only)."""

from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from collect_kimi3 import Collector, request_bytes, valid_path


class Response(BytesIO):
    def __init__(self, body=b"12345678", status=206, headers=None):
        super().__init__(body)
        self.status = status
        self.headers = headers if headers is not None else {
            "Content-Range": "bytes 0-7/999999999999", "Content-Length": "8"
        }
        self.read_called = False

    def read(self, size=-1):
        self.read_called = True
        return super().read(size)


class CollectorSafetyTests(unittest.TestCase):
    def test_exact_range_is_accepted(self):
        response = Response()
        with patch("collect_kimi3.urlopen", return_value=response):
            data, _ = request_bytes("https://example.invalid/weights", 8, (0, 7))
        self.assertEqual(data, b"12345678")

    def test_ignored_range_is_rejected_before_body_read(self):
        response = Response(status=200)
        with patch("collect_kimi3.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Range"):
                request_bytes("https://example.invalid/weights", 8, (0, 7))
        self.assertFalse(response.read_called)

    def test_wrong_range_is_rejected_before_body_read(self):
        response = Response(headers={"Content-Range": "bytes 0-15/100"})
        with patch("collect_kimi3.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Range"):
                request_bytes("https://example.invalid/weights", 8, (0, 7))
        self.assertFalse(response.read_called)

    def test_content_length_limit_is_checked_before_read(self):
        response = Response(status=200, headers={"Content-Length": "999999999999"})
        with patch("collect_kimi3.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "size limit"):
                request_bytes("https://example.invalid/config", 8)
        self.assertFalse(response.read_called)

    def test_stream_limit_without_content_length(self):
        response = Response(body=b"123456789", status=200, headers={})
        with patch("collect_kimi3.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "size limit"):
                request_bytes("https://example.invalid/config", 8)

    def test_truncated_range_is_rejected(self):
        response = Response(body=b"1234")
        with patch("collect_kimi3.urlopen", return_value=response):
            with self.assertRaisesRegex(ValueError, "Truncated"):
                request_bytes("https://example.invalid/weights", 8, (0, 7))

    def test_paths_cannot_escape_root(self):
        for value in ("../secret", "/etc/passwd", "a/../../secret", "a\\secret"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                valid_path(value)

    def test_evidence_cannot_be_silently_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = Collector(Path(directory))
            collector.save("config.json", b"{}", "https://example.invalid/config")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                collector.save("config.json", b"[]", "https://example.invalid/config")
            self.assertEqual((Path(directory) / "config.json").read_bytes(), b"{}")

    def test_response_commit_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            collector = Collector(Path(directory))
            with patch("collect_kimi3.request_bytes", return_value=(b"{}", "b" * 40)):
                with self.assertRaisesRegex(ValueError, "commit"):
                    collector.get("config.json", "https://example.invalid/config", commit="a" * 40)
            self.assertEqual(collector.records, [])


if __name__ == "__main__":
    unittest.main()
