"""Known-answer tests for the calibration's measured side (experiments/calibration).

They cover the load subsets, the arrival scaling, the prompts built from hash
ids, and TTFT and TBT measured against a local stub server that streams vLLM's
completions format at known delays. The stub run is the positive control: a
client that ignored the first-token delay would report TTFT near zero.
"""

import json
import socket
import statistics
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "experiments" / "calibration"
if str(CALIBRATION) not in sys.path:
    sys.path.insert(0, str(CALIBRATION))

import loads  # noqa: E402
import replay  # noqa: E402

FIRST_S, STEP_S, TOKENS = 0.08, 0.02, 6
TTFT_TOL_S = 0.03  # thread scheduling between the stub's write and the client's read
SENT = []  # per request: when the stub received it and when it wrote each token


class StubVllm(BaseHTTPRequestHandler):
    """vLLM's streaming /v1/completions with per-chunk usage counts."""

    def do_POST(self):  # noqa: N802
        got = time.perf_counter()
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/completions"
        assert body["ignore_eos"] is True and body["max_tokens"] == TOKENS
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        writes = []
        time.sleep(FIRST_S)
        for k in range(1, TOKENS + 1):
            if k > 1:
                time.sleep(STEP_S)
            text = "" if k == 3 else "x"  # a token with no text still counts
            chunk = {
                "choices": [{"index": 0, "text": text}],
                "usage": {"completion_tokens": k},
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
            writes.append(time.perf_counter())
        self.wfile.write(b"data: [DONE]\n\n")
        SENT.append((got, writes))

    def log_message(self, *_):
        pass


class LoadSubsetTest(unittest.TestCase):
    def rows(self):
        return [
            {"timestamp": 0.0, "input_length": 100, "output_length": 10},
            {"timestamp": 30.0, "input_length": 40_000, "output_length": 961},
            {"timestamp": 50.0, "input_length": 100, "output_length": 10},
            {"timestamp": 70.0, "input_length": 100, "output_length": 10},
        ]

    def test_subset_keeps_arrivals_inside_the_span_and_drops_long_requests(self):
        # At load 0.05 the scaled arrivals are 0, 600, 1000 and 1400 s, so only
        # the first two are inside 10 minutes; the second exceeds 40,960 tokens.
        kept, dropped = loads.subset(self.rows(), 0.05, minutes=10)
        self.assertEqual([r["timestamp"] for r in kept], [0.0])
        self.assertEqual(dropped, 0)
        kept, dropped = loads.subset(self.rows(), 0.1, minutes=10)
        self.assertEqual([r["timestamp"] for r in kept], [0.0, 50.0])
        self.assertEqual(dropped, 1)

    def test_scaled_arrivals_and_offered_rate(self):
        rows = [{"timestamp": t} for t in (10.0, 13.0, 16.0)]
        self.assertEqual(loads.scaled_arrivals(rows, 0.5), [0.0, 6.0, 12.0])
        self.assertAlmostEqual(loads.offered_rate(rows, 0.5), 2 / 12)

    def test_write_subsets_names_files_and_records_counts(self):
        import tempfile

        with tempfile.TemporaryDirectory() as folder:
            window = Path(folder) / "traceA_w0.jsonl"
            window.write_text("".join(json.dumps(r) + "\n" for r in self.rows()))
            manifest = loads.write_subsets(window, [0.1], Path(folder) / "out")
            self.assertEqual(manifest[0]["file"], "traceA_w0_x0.1.jsonl")
            self.assertEqual(manifest[0]["requests"], 2)
            self.assertEqual(manifest[0]["dropped_over_context"], 1)


class PromptTest(unittest.TestCase):
    def test_prompts_have_exact_lengths_and_share_prefixes(self):
        a = {"input_length": 40, "output_length": 5, "hash_ids": [0, 1], "timestamp": 0}
        b = {"input_length": 35, "output_length": 5, "hash_ids": [0, 7], "timestamp": 1}
        pa, pb = replay.prompt_ids(a), replay.prompt_ids(b)
        self.assertEqual((len(pa), len(pb)), (40, 35))
        self.assertEqual(pa[:16], pb[:16])
        self.assertNotEqual(pa[16:32], pb[16:32])

    def test_the_trace_collision_codex_found_is_now_two_prefixes(self):
        # Rows 18 and 96 of traceA_w0 share three hash ids and differ in the fourth
        # (2539 and 8295). The earlier block encoding mapped both to the same 16
        # tokens, so the two distinct prefix paths became one prompt prefix.
        shared = [11, 12, 13]
        a = {"input_length": 64, "output_length": 1, "hash_ids": shared + [2539]}
        b = {"input_length": 64, "output_length": 1, "hash_ids": shared + [8295]}
        pa, pb = replay.prompt_ids(a), replay.prompt_ids(b)
        self.assertEqual(pa[:48], pb[:48])  # the shared path stays shared
        self.assertNotEqual(pa[48:], pb[48:])  # the distinct block stays distinct

    def test_block_encodings_are_distinct_across_the_trace_id_range(self):
        # traceA_w0's largest hash id is 298,295, so ids 0 to 299,999 cover it:
        # they give 300,000 different 16-token blocks, every token in the vocabulary.
        blocks = {tuple(replay.block_tokens(i)) for i in range(300_000)}
        self.assertEqual(len(blocks), 300_000)
        sample = replay.block_tokens(123_456)
        self.assertTrue(
            all(
                replay.VOCAB_LO <= t < replay.VOCAB_LO + replay.VOCAB_SPAN
                for t in sample
            )
        )

    def test_body_asks_for_exact_output_without_a_chat_template(self):
        row = {"input_length": 20, "output_length": 7, "hash_ids": [3]}
        body = json.loads(replay.request_body(row, "m"))
        self.assertEqual(body["max_tokens"], 7)
        self.assertEqual(body["min_tokens"], 7)
        self.assertTrue(body["ignore_eos"])
        self.assertIsInstance(body["prompt"], list)  # token ids, never chat messages

    def test_one_token_output_has_zero_tbt_as_in_tokensim(self):
        record = {"scheduled": 1.0, "first": 1.5, "last": 1.5, "tokens": 1}
        self.assertEqual(replay.timings(record), {"ttft_s": 0.5, "tbt_s": 0.0})


class StubReplayTest(unittest.TestCase):
    def test_ttft_and_tbt_against_a_stub_with_known_delays(self):
        SENT.clear()
        server = ThreadingHTTPServer(("127.0.0.1", 0), StubVllm)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            rows = [
                {
                    "timestamp": t,
                    "input_length": 32,
                    "output_length": TOKENS,
                    "hash_ids": [0, 1],
                }
                for t in (0.0, 0.02, 0.04)
            ]
            url = f"http://127.0.0.1:{server.server_address[1]}"
            result = replay.replay(url, rows, 1.0, "m")
        finally:
            server.shutdown()
        records = result["requests"]
        self.assertEqual(len(SENT), 3)
        self.assertTrue(all(r["tokens"] == TOKENS for r in records))
        true_ttft = statistics.median(w[0] - got for got, w in SENT)
        true_tbt = statistics.median((w[-1] - w[0]) / (len(w) - 1) for _, w in SENT)
        ttft = statistics.median(r["ttft_s"] for r in records)
        tbt = statistics.median(r["tbt_s"] for r in records)
        self.assertGreaterEqual(true_ttft, FIRST_S)
        self.assertAlmostEqual(ttft, true_ttft, delta=TTFT_TOL_S)
        self.assertAlmostEqual(tbt, true_tbt, delta=0.003)
        self.assertGreater(abs(0.0 - true_ttft), TTFT_TOL_S)  # the positive control

    def test_two_hundred_concurrent_streams_are_sent_on_time(self):
        """Near saturation hundreds of streams are open at once; sends must not lag."""
        SENT.clear()
        server = ThreadingHTTPServer(("127.0.0.1", 0), StubVllm)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            rows = [
                {
                    "timestamp": 0.002 * i,
                    "input_length": 64,
                    "output_length": TOKENS,
                    "hash_ids": [i, i + 1],
                }
                for i in range(200)
            ]
            url = f"http://127.0.0.1:{server.server_address[1]}"
            result = replay.replay(url, rows, 1.0, "m")
        finally:
            server.shutdown()
        records = result["requests"]
        lags = sorted(r["send_lag_s"] for r in records)
        self.assertEqual(sum(1 for r in records if r["ttft_s"] is not None), 200)
        self.assertLess(lags[int(0.99 * len(lags)) - 1], 0.05)


if __name__ == "__main__":
    unittest.main()
