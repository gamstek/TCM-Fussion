"""规划请求 SSE 流式解析回归（不访问网络）。"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from adjudicator import AdjudicatorClient
from TCM_Fusion.lib.runtime import hard_calls


class _FakeResponse:
    def __init__(self, lines, content_type="text/event-stream", status=200):
        self.status = status
        self.headers = {"Content-Type": content_type}
        self._lines = [line.encode("utf-8") for line in lines]
        self._body = "".join(lines).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self._lines)

    def read(self):
        return self._body


class PlannerStreamTest(unittest.TestCase):
    def _client(self):
        client = AdjudicatorClient.__new__(AdjudicatorClient)
        client.base_url = "http://localhost"
        client.api_key = "test"
        client.timeout_s = 5
        client.last_http_status = None
        return client

    def test_sse_deltas_and_usage(self):
        chunks = [
            'data: {"choices":[{"delta":{"reasoning_content":"先"}}]}\n',
            'data: {"choices":[{"delta":{"reasoning_content":"看"}}]}\n',
            'data: {"choices":[{"delta":{"content":"{\\"action_id\\":"}}]}\n',
            'data: {"choices":[{"delta":{"content":"\\"A1\\"}"}}]}\n',
            'data: {"choices":[],"usage":{"total_tokens":12}}\n',
            'data: [DONE]\n',
        ]
        seen = []
        with patch("urllib.request.urlopen", return_value=_FakeResponse(chunks)):
            body = self._client()._post_stream(
                {"model": "m"}, lambda kind, text: seen.append((kind, text)))
        self.assertEqual([kind for kind, _ in seen],
                         ["reasoning", "reasoning", "content", "content"])
        self.assertEqual(body["choices"][0]["message"]["reasoning_content"], "先看")
        self.assertEqual(body["choices"][0]["message"]["content"], '{"action_id":"A1"}')
        self.assertEqual(body["usage"]["total_tokens"], 12)

    def test_plain_json_fallback_emits_once(self):
        payload = {"choices": [{"message": {"content": "ok",
                                            "reasoning_content": "想"}}]}
        seen = []
        with patch("urllib.request.urlopen",
                   return_value=_FakeResponse([json.dumps(payload)],
                                              content_type="application/json")):
            body = self._client()._post_stream(
                {"model": "m"}, lambda kind, text: seen.append((kind, text)))
        self.assertEqual(seen, [("reasoning", "想"), ("content", "ok")])
        self.assertEqual(body["choices"][0]["message"]["content"], "ok")

    def test_worker_writes_incremental_stream_file(self):
        class FakeClient:
            headers_seconds = 0.0

            def __init__(self, path):
                self.timeout_s = 5

            def _http_headers_received(self, status):
                self.last_http_status = status

            def _post_stream(self, payload, on_delta):
                on_delta("reasoning", "先")
                on_delta("content", "ok")
                return {"choices": [{"message": {"content": "ok",
                                                  "reasoning_content": "先"}}],
                        "usage": {"total_tokens": 3}}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            request = root / "input.json"
            output = root / "output.json"
            stream = root / "stream.jsonl"
            request.write_text(json.dumps({
                "payload": {"model": "m"}, "timeout": 5,
                "stream_path": str(stream)}), encoding="utf-8")
            with patch("adjudicator.AdjudicatorClient", FakeClient):
                hard_calls.worker(request, output)
            result = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(result["body"]["choices"][0]["message"]["content"], "ok")
            rows = [json.loads(line) for line in
                    stream.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows, [{"type": "reasoning", "delta": "先"},
                                    {"type": "content", "delta": "ok"}])


if __name__ == "__main__":
    unittest.main()
