"""A deliberately small, fixed-workflow agent. Only Gemini chooses the review priority."""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import statistics
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from workflow import DEFAULT_ROWS, ReportRun, generate, ms

MODEL = "gemini-3.5-flash-lite"
AGENT = "ProcurementReport"
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 160}


SDK_OPTIONS = {
    "traces_sample_rate": 1.0, "server_name": "synthetic-demo",
    "environment": "synthetic-demo", "release": "procurement-demo@1",
    "default_integrations": False, "auto_enabling_integrations": False,
    "include_local_variables": False,
    "data_collection": {"user_info": False, "http_bodies": [],
                        "gen_ai": {"inputs": False, "outputs": False}},
}


def init_sentry():
    dsn = os.environ.get("SENTRY_DSN", "").strip()
    if not dsn:
        raise ValueError("--sentry requires SENTRY_DSN in this terminal")
    try:
        import sentry_sdk
    except ImportError:
        raise ValueError("Install requirements.txt in the active environment") from None
    try:
        sentry_sdk.init(dsn=dsn, **SDK_OPTIONS)
    except Exception:
        raise ValueError("Sentry initialization failed; check SDK version and project DSN") from None
    return sentry_sdk


def make_tracer(sdk, mode: str, run_id: str):
    @contextmanager
    def trace(operation: str, name: str):
        if sdk is None:
            yield {}
            return
        attrs = {"gen_ai.operation.name": operation, "gen_ai.agent.name": AGENT,
                 "gen_ai.conversation.id": run_id, "demo.variant": mode,
                 "gen_ai.pipeline.name": "procurement-report"}
        if operation == "execute_tool":
            attrs["gen_ai.tool.name"] = name
        elif operation == "chat":
            attrs.update({"gen_ai.provider.name": "google", "gen_ai.request.model": name,
                          "gen_ai.request.temperature": OPTIONS["temperature"],
                          "gen_ai.request.seed": str(OPTIONS["seed"]),
                          "gen_ai.request.max_tokens": OPTIONS["num_predict"],
                          "gen_ai.response.streaming": False})
        with sdk.start_span(op="gen_ai." + operation, name=f"{operation} {name}") as span:
            try:
                yield attrs
            finally:
                for key, value in attrs.items():
                    span.set_data(key, value)
    return trace


def model_request(report: dict) -> dict:
    queues = report["exceptions"]["queues"]
    active = [k for k, v in queues.items() if v["count"]]
    if not active:
        raise ValueError("No exceptions; this demo expects populated queues")
    schema = {
        "type": "object",
        "properties": {"priority": {"type": "string", "enum": active},
                       "next_step": {"type": "string", "minLength": 1}},
        "required": ["priority", "next_step"], "additionalProperties": False,
    }
    prompt = (
        "Review the following synthetic purchase order summary. Choose which exception "
        "queue a human should review first. Consider count and total order value; "
        "the queues can overlap. Do not treat order value as loss. Return JSON only. "
        f"Set priority to one of {active}. In next_step suggest one practical, short "
        "English verification step without numbers. Do not approve, reject or change orders. "
        + json.dumps(report, sort_keys=True)
    )
    return {"model": MODEL, "stream": False, "options": OPTIONS,
            "format": schema, "messages": [{"role": "user", "content": prompt}]}


def post_chat(payload: dict) -> dict:
    import urllib.request
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required for model calls (or use --offline)")
    prompt = payload["messages"][0]["content"]
    body = {"contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 160,
                                 "responseMimeType": "application/json",
                                 "responseSchema": {"type":"object","properties":{"priority":{"type":"string","enum":payload["format"]["properties"]["priority"]["enum"]},"next_step":{"type":"string"}},"required":["priority","next_step"]}}}
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-goog-api-key": api_key}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as res:
            data = json.loads(res.read())
    except Exception as exc:
        raise ValueError(f"Gemini call failed: {type(exc).__name__}") from None
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        usage = data["usageMetadata"]
        return {"done": True, "model": MODEL, "done_reason": "stop",
                "prompt_eval_count": usage["promptTokenCount"],
                "eval_count": usage["candidatesTokenCount"],
                "message": {"content": text}}
    except (KeyError, IndexError, TypeError):
        raise ValueError("Gemini response missing content/usage") from None


def recommend(report: dict, trace) -> dict:
    payload = model_request(report)
    with trace("chat", MODEL) as attrs:
        start = time.perf_counter_ns()
        response = post_chat(payload)
        elapsed = ms(start)
        if not isinstance(response, dict) or response.get("done") is not True:
            raise ValueError("Gemini did not complete")
        if response.get("model") != MODEL:
            raise ValueError("Gemini model did not match the requested local tag")
        attrs["gen_ai.response.model"] = response["model"]
        usage = {"input_tokens": response.get("prompt_eval_count"),
                 "output_tokens": response.get("eval_count")}
        if any(type(v) is not int or v < 0 for v in usage.values()):
            raise ValueError("Missing or invalid Gemini token counts; refusing estimates")
        usage["total_tokens"] = sum(usage.values())
        for key, value in usage.items():
            attrs["gen_ai.usage." + key] = value
        if response.get("done_reason") != "stop":
            raise ValueError("Unexpected or truncated Gemini completion")
        attrs["gen_ai.response.finish_reasons"] = '["stop"]'
        try:
            result = json.loads(response["message"]["content"])
            if (not isinstance(result, dict) or set(result) != {"priority", "next_step"}
                    or result["priority"] not in payload["format"]["properties"]["priority"]["enum"]
                    or not isinstance(result["next_step"], str) or not result["next_step"].strip()):
                raise ValueError
        except (KeyError, TypeError, ValueError):
            raise ValueError("Invalid review recommendation; inspect this run, do not submit") from None
        return {"name": MODEL, "usage": usage, "latency_ms": round(elapsed, 3),
                "recommendation": result}


def review_exception_group(report: dict, recommendation: dict, trace) -> dict:
    """A bounded, read-only model-directed action, never free-text execution."""
    with trace("execute_tool", "review_exception_group") as attrs:
        attrs["demo.source"] = "computed_report"
        checks = {
            "missing_approval": "Match the approval log to each PO and its authorized approver.",
            "over_limit": "Check the agreed ceiling and signed amendments for each PO.",
        }
        key = recommendation["priority"]
        queue = report["exceptions"]["queues"][key]
        return {"queue": key, "check": checks[key], "sample_ids": queue["sample_ids"],
                "remaining_count": queue["count"] - len(queue["sample_ids"])}


def digest(report: dict) -> str:
    return hashlib.sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()


def execute(path: Path, mode: str, offline: bool, sdk=None) -> dict:
    if offline and sdk is not None:
        raise ValueError("Offline runs cannot use Sentry")
    run_id = uuid.uuid4().hex
    trace = make_tracer(sdk, mode, run_id)
    tx_name = "procurement-report." + mode
    tx = sdk.start_transaction(op="task", name=tx_name) if sdk else nullcontext()
    with tx as transaction:
        start = time.perf_counter_ns()
        if transaction is not None:
            transaction.set_tag("variant", mode)
        with trace("invoke_agent", AGENT) as attrs:
            tools = ReportRun(path, mode, trace)
            tools_start = time.perf_counter_ns()
            report = tools.report()
            tools_ms = ms(tools_start)
            attrs.update({"demo.csv_reads": tools.csv_reads, "demo.snapshot_hits": tools.snapshot_hits})
            model = None if offline else recommend(report, trace)
            review = None if offline else review_exception_group(report, model["recommendation"], trace)
        elapsed = ms(start)
    return {"mode": mode, "run_id": run_id, "trace_id": transaction.trace_id if sdk else None,
            "csv_reads": tools.csv_reads, "snapshot_hits": tools.snapshot_hits,
            "csv_parse_ms": round(tools.csv_parse_ms, 3), "tools_ms": round(tools_ms, 3),
            "wall_ms": round(elapsed, 3), "model": model,
            "review": review, "report_sha256": digest(report), "report": report}


def sequence(mode: str, pairs: int):
    for i in range(pairs):
        if mode == "compare":
            yield from (("before", "after") if i % 2 == 0 else ("after", "before"))
        else:
            yield mode


def summarize(runs: list[dict]) -> dict:
    summary = {}
    for mode in ("before", "after"):
        subset = [r for r in runs if r["mode"] == mode]
        if subset:
            summary[mode] = {"n": len(subset)}
            for key in ("csv_reads", "snapshot_hits", "csv_parse_ms", "tools_ms", "wall_ms"):
                summary[mode]["median_" + key] = round(statistics.median(r[key] for r in subset), 3)
    return summary


def experiment(args, sdk=None) -> dict:
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "synthetic-orders.csv"
        csv_hash = generate(path, args.rows)
        for mode in sequence(args.mode, args.pairs):
            record = execute(path, mode, args.offline, sdk)
            runs.append(record)
            print(f"{mode}: {record['csv_reads']} CSV reads, {record['snapshot_hits']} hits, "
                  f"tools={record['tools_ms']} ms, wall={record['wall_ms']} ms, "
                  f"trace={record['trace_id'] or 'off'}", file=sys.stderr)
    equal = all(r["report"] == runs[0]["report"] for r in runs) if len(runs) > 1 else None
    return {
        "notice": "Planted synthetic comparison. Not production or proof of Sentry ingestion.",
        "status": "OFFLINE_TOOLS_ONLY_NOT_PROOF" if args.offline else
                  ("SENTRY_REQUESTED_VERIFY_IN_UI" if sdk else "LOCAL_MODEL_ONLY"),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "csv_sha256": csv_hash, "rows": args.rows, "reports_equal": equal,
        "summary": summarize(runs), "runs": runs,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["before", "after", "compare"])
    parser.add_argument("--pairs", type=int, help="1–10 alternating pairs; compare only")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS, help="100–100000 synthetic orders")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--offline", action="store_true", help="Tools only; no proof of model or traces")
    modes.add_argument("--sentry", action="store_true", help="Opt in to sending spans via SENTRY_DSN")
    parser.add_argument("--out", type=Path, help="Write new JSON file (default: stdout)")
    args = parser.parse_args(argv)
    if not 100 <= args.rows <= 100_000:
        parser.error("--rows must be 100–100000")
    if args.pairs is None:
        args.pairs = 3 if args.mode == "compare" else 1
    elif args.mode != "compare" or not 1 <= args.pairs <= 10:
        parser.error("--pairs requires compare and must be 1–10")
    if args.out and (args.out.exists() or not args.out.parent.is_dir()):
        parser.error("--out needs a new filename in an existing directory")
    sdk = None
    try:
        sdk = init_sentry() if args.sentry else None
        result = experiment(args, sdk)
        data = json.dumps(result, indent=2) + "\n"
        if args.out:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(data)
            print(f"{result['status']} | reports_equal={result['reports_equal']} | {args.out}",
                  file=sys.stderr)
        else:
            print(data, end="")
        return 1 if result["reports_equal"] is False else 0
    except (ValueError, OSError) as exc:
        print(f"Stopped: {exc}", file=sys.stderr)
        return 1
    finally:
        if sdk is not None:
            sdk.flush(timeout=10)


if __name__ == "__main__":
    sys.exit(main())
