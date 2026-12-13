# ProcurementReport — Sentry Agent Tracing demo

A small Python agent over a synthetic purchasing dataset (25,000 generated
orders, no real data). It answers a spend report + exception count, then asks
Gemini 3.5 Flash Lite which exception queue a human should review first.

The point of the demo: in the `before` variant each of the three report tools
opens and parses the same CSV itself (3 reads). In the `after` variant the
tools share a run-local snapshot (1 read, 2 snapshot hits). Sentry Agent
Tracing spans (`gen_ai.invoke_agent`, `gen_ai.execute_tool`, `gen_ai.chat`)
make the redundancy visible — and show it happens before the model is called.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m unittest -v

# Offline (tools only, no model, no Sentry):
.venv/bin/python agent.py compare --offline --pairs 3 --out offline.json

# Real model calls (Gemini API key required):
export GEMINI_API_KEY="..."        # your own key; never commit it
.venv/bin/python agent.py compare --pairs 3 --out comparison-local.json

# Send traces to Sentry:
export SENTRY_DSN="..."            # your Sentry project DSN
.venv/bin/python agent.py compare --sentry --pairs 3 --out comparison-sentry.json
```

Environment variables: `GEMINI_API_KEY` (model calls), `SENTRY_DSN`
(only with `--sentry`). No secrets are stored in this repository.

## Measured result

See `comparison.json` (6 interleaved runs, medians): CSV reads 3 → 1,
tool time 137.5 ms → 47.6 ms, end-to-end 1,402 ms → 1,393 ms
(model latency dominates), input tokens unchanged at 340.
Reports are identical across variants (`reports_equal: true`).

Submission for the DEV × Sentry Agent Tracing Challenge.
