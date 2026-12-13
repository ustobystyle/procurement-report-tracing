"""Contract tests only. Fixtures never contact Gemini or a Sentry server."""
import contextlib
import importlib.util
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import agent
import workflow


def fixture(priority="over_limit"):
    # Numbers here are intentionally tiny test sentinels, never benchmark data.
    return {"done": True, "model": agent.MODEL, "done_reason": "stop",
            "prompt_eval_count": 1, "eval_count": 2,
            "message": {"content": json.dumps({"priority": priority, "next_step": "TEST ONLY"})}}


class Trial(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "demo.csv"
        workflow.generate(self.data, 100)

    def test_default_report_control_and_overlap(self):
        sha = workflow.generate(self.data, workflow.DEFAULT_ROWS)
        self.assertEqual(sha, "44ff0a48fdab0c005cdcd02da394c2e93d11253bcd62b1c2245b50720b6954a3")
        record = agent.execute(self.data, "after", True)
        report = record["report"]
        self.assertEqual(report["control"], {"rows": 25000, "total_cents": 1149877500})
        self.assertEqual(sum(report["category_cents"].values()), 1149877500)
        queues = report["exceptions"]["queues"]
        self.assertEqual(queues["over_limit"]["count"], 1470)
        self.assertEqual(queues["missing_approval"]["count"], 1086)
        self.assertEqual(report["exceptions"]["unique_flagged"], 2493)

    def test_real_file_opens_and_report_parity(self):
        opened = []
        original_open = Path.open

        def count_open(path, *args, **kwargs):
            opened.append(path)
            return original_open(path, *args, **kwargs)

        with patch.object(Path, "open", count_open):
            before = agent.execute(self.data, "before", True)
            self.assertEqual(opened, [self.data] * 3)
            opened.clear()
            after = agent.execute(self.data, "after", True)
            self.assertEqual(opened, [self.data])
        self.assertEqual(before["report_sha256"], after["report_sha256"])
        self.assertEqual(before["report"], after["report"])
        self.assertEqual((before["snapshot_hits"], after["snapshot_hits"]), (0, 2))

    def test_cache_does_not_survive_next_run(self):
        first = agent.execute(self.data, "after", True)
        workflow.generate(self.data, 101)
        second = agent.execute(self.data, "after", True)
        self.assertNotEqual(first["report_sha256"], second["report_sha256"])
        self.assertEqual(second["report"]["control"]["rows"], 101)
        self.assertEqual(second["csv_reads"], 1)

    def test_reconciliation_stops_before_chat(self):
        with patch("workflow.aggregate_spend", lambda _: {"bad": 0}), patch("agent.post_chat") as api:
            with self.assertRaisesRegex(ValueError, "reconcile"):
                agent.execute(self.data, "before", False)
            api.assert_not_called()

    def test_offline_cli_is_not_evidence(self):
        out = self.data.with_suffix(".json")
        args = ["compare", "--offline", "--rows", "100", "--pairs", "3", "--out", str(out)]
        with patch("agent.post_chat") as api, patch("agent.init_sentry") as sdk, \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(agent.main(args), 0)
            api.assert_not_called()
            sdk.assert_not_called()
            with self.assertRaises(SystemExit):
                agent.main(args)  # no overwrite
        result = json.loads(out.read_text())
        self.assertTrue(result["reports_equal"])
        self.assertEqual(result["status"], "OFFLINE_TOOLS_ONLY_NOT_PROOF")
        self.assertEqual([r["csv_reads"] for r in result["runs"]], [3, 1, 1, 3, 3, 1])
        for run in result["runs"]:
            self.assertIsNone(run["trace_id"])
            self.assertIsNone(run["model"])
            self.assertIsNone(run["review"])

    def test_opt_in_required(self):
        with patch.dict(os.environ, {"SENTRY_DSN": ""}), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                agent.main(["before", "--offline", "--sentry"])
            self.assertEqual(agent.main(["before", "--sentry"]), 1)

    def test_chat_contract_and_bounded_followup(self):
        requests = []
        for mode, key in [("before", "over_limit"), ("after", "missing_approval")]:
            with patch("agent.post_chat", return_value=fixture(key)) as api:
                run = agent.execute(self.data, mode, False)
                api.assert_called_once()
                requests.append(api.call_args.args[0])
            self.assertEqual(run["review"]["queue"], key)
            self.assertEqual(run["review"]["sample_ids"],
                             run["report"]["exceptions"]["queues"][key]["sample_ids"])
            self.assertEqual(run["model"]["usage"]["total_tokens"], 3)
        self.assertEqual(requests[0], requests[1])
        self.assertFalse(requests[0]["stream"])

    def test_rejects_bad_model_response_without_retry(self):
        for bad in [fixture("unexpected"), dict(fixture(), done=False),
                    dict(fixture(), prompt_eval_count=None), dict(fixture(), eval_count=-1),
                    dict(fixture(), done_reason="length"), dict(fixture(), model="unrequested")]:
            with patch("agent.post_chat", return_value=bad) as api:
                with self.assertRaises(ValueError):
                    agent.execute(self.data, "after", False)
                api.assert_called_once()

    @unittest.skipUnless(importlib.util.find_spec("sentry_sdk"), "install requirements.txt for SDK check")
    def test_sdk_in_memory_envelopes_no_dsn_no_network(self):
        import sentry_sdk
        from sentry_sdk.transport import Transport

        spans = []

        class MemoryOnly(Transport):
            def capture_envelope(self, envelope):
                for item in envelope.items:
                    if item.type == "span":
                        spans.extend(item.payload.json["items"])

        sentry_sdk.init(dsn="", transport=MemoryOnly(), **agent.SDK_OPTIONS)
        self.addCleanup(sentry_sdk.get_client().close)
        for mode, count in (("before", 3), ("after", 1)):
            spans.clear()
            with patch("agent.post_chat", return_value=fixture()):
                run = agent.execute(self.data, mode, False, sentry_sdk)
            sentry_sdk.flush()
            self.assertEqual(len(spans), count + 6)
            self.assertEqual({s["trace_id"] for s in spans}, {run["trace_id"]})
            self.assertNotIn("TEST ONLY", json.dumps(spans))
            self.assertNotIn("PO-000017", json.dumps(spans))
            by_id = {s["span_id"]: s["name"] for s in spans}
            for span in spans:
                attrs = {k: v["value"] for k, v in span["attributes"].items()}
                name = span["name"]
                op, label = name.split(" ", 1)
                self.assertEqual(attrs["sentry.op"], "gen_ai." + op)
                self.assertEqual(attrs["gen_ai.operation.name"], op)
                self.assertEqual(attrs["gen_ai.agent.name"], agent.AGENT)
                self.assertEqual(attrs["gen_ai.conversation.id"], run["run_id"])
                self.assertEqual(attrs["sentry.segment.name"], "procurement-report." + mode)
                if op == "invoke_agent":
                    self.assertEqual(attrs["demo.csv_reads"], count)
                    self.assertEqual(span["parent_span_id"], attrs["sentry.segment.id"])
                else:
                    parent = "invoke_agent " + agent.AGENT
                    if op == "execute_tool":
                        self.assertEqual(attrs["gen_ai.tool.name"], label)
                        if label == "read_csv":
                            parent = "execute_tool " + attrs["demo.reader"]
                    elif op == "chat":
                        self.assertEqual(attrs["gen_ai.request.model"], agent.MODEL)
                        self.assertEqual(attrs["gen_ai.response.model"], agent.MODEL)
                        self.assertEqual(attrs["gen_ai.provider.name"], "google")
                        for key, val in run["model"]["usage"].items():
                            self.assertEqual(attrs["gen_ai.usage." + key], val)
                    self.assertEqual(by_id[span["parent_span_id"]], parent)
            self.assertEqual(list(by_id.values()).count("execute_tool read_csv"), count)
            self.assertIn("execute_tool review_exception_group", by_id.values())
            self.assertIn("chat " + agent.MODEL, by_id.values())


if __name__ == "__main__":
    unittest.main()
