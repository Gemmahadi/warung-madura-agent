# Warung Madura Shopkeeper Agent — traced with Sentry

An AI shopkeeper for an Indonesian neighbourhood shop (*warung*), built for
the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)
on DEV. It's the shop from our game *Warung Madura* (GEMMA WORKS), except the
customers now talk back in casual Indonesian slang — and the agent has to
handle money, stock and the debt book correctly.

The sign on the shop says **BISA NGUTANG SEDIKIT** — "you may owe a little".
So debt is allowed, but capped at Rp50.000 per customer. Customers pay with
banknote slang (*selembar merah* = the red Rp100.000 note, *selembar biru* =
Rp50.000), order coffee by the strip (*serenceng* = 10 sachets), and ask for
eggs by the half-kilo even though eggs are sold per piece.

## Why tools decide, the model proposes

The model never touches money or stock directly. Every price, stock check,
sale, return and debt entry goes through a validating tool
(`check_stock`, `check_debt`, `record_sale`, `record_return`,
`record_debt_payment`). `record_sale` validates stock, payment and the debt
limit atomically and returns a structured error instead of committing a bad
sale. The agent's job is to translate slang into tool calls and report the
tool's numbers — never its own arithmetic.

## Tracing

Manual instrumentation with `sentry-sdk` 3.1 following Sentry's GenAI span
conventions, because the agent loop is hand-written:

```
invoke_agent Warung Madura Shopkeeper (lean)   gen_ai.invoke_agent
├── chat <model>                               gen_ai.chat
├── execute_tool record_sale                   gen_ai.execute_tool
└── chat <model>                               gen_ai.chat
```

Each `gen_ai.chat` span carries `gen_ai.request.model`, input/output
messages and `gen_ai.usage.input_tokens` / `output_tokens` / `total_tokens`
from the provider's usage field. Each `gen_ai.execute_tool` span carries the
arguments, the result, and — on a rejected sale — an error status plus
`error.type` (`out_of_stock`, `debt_limit_exceeded`, `overpayment`, …).
Every span in a customer conversation shares one `gen_ai.conversation.id`,
so multi-turn customers show up in Sentry's Conversations view.

## Three versions, graded on shop state

`run_eval.py` sends 10 customers past the agent; `run_conversations.py`
sends 5 multi-turn customers. Grading checks the final shop state (stock,
debt book, cash), not the prose — a fluent answer that sold a sold-out item
fails.

| version | design | single-turn | tokens | tool errors |
|---|---|---|---|---|
| `naive` (v1) | catalog + debt book dumped in the prompt, tools optional, stateless per turn | 9/10 | 15,558 | 0 |
| `guarded` (v2) | must check stock/debt before every sale | 9/10 | 17,279 | 2 |
| `lean` (v3) | one validating tool call per transaction, conversation history, returns | 10/10 | 19,288 | 6 |

(Model: `gpt-6-luna-free` via an OpenAI-compatible gateway; same 10
customers each run. Multi-turn: naive 3/5; lean 5/5 on a second model after
the first gateway hit its free quota — see the DEV post for details.)

What the traces showed, in short: v1's zero tool errors were not health —
it silently adjusted a Rp50.000 debt payment down to the Rp45.000 actually
owed and invented change, verbally cancelled a committed sale, and didn't
know what *serenceng* means. v2 fixed the silence but paid for a redundant
`check_stock` span before every sale. v3 surfaces every rejection as a red
tool span and passes everything — and costs *more* tokens, because every
rejected sale buys a second model call and ~91% of tokens are input
(tool schemas + history resent each step). Correctness first; the token
bill is the next thing to attack, and now it's measurable.

## Run it

```bash
pip install -r requirements.txt
export LLM_BASE_URL=https://api.openai.com/v1   # any OpenAI-compatible API
export LLM_API_KEY=...                          # your key
export LLM_MODEL=gpt-6-luna-free                # any tool-calling model
export SENTRY_DSN=...                           # optional; free Developer plan works
WARUNG_MODE=lean python3 run_eval.py
WARUNG_MODE=naive python3 run_conversations.py
```

Without `SENTRY_DSN`, spans are mirrored to a local `traces-<mode>.jsonl`.
`LLM_PROVIDER=gemini` switches to Gemini's native function-calling API
(`LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta`,
`LLM_API_KEY` = Gemini API key).

## Demo

`demo/index.html` is a static page with the real recorded runs (customer,
agent reply, tool calls, tokens) — open it in a browser, no server needed.

MIT licensed. Built by GEMMA WORKS, Indonesia.
