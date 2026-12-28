#!/usr/bin/env python3
"""Warung Madura shopkeeper agent, traced with Sentry Agent Tracing.

A tiny Indonesian neighbourhood-shop ("warung") agent. Customers order in
casual Indonesian slang, pay with banknote slang ("selembar merah" = the red
Rp100.000 note), sometimes ask to put it on the debt book ("ngutang") — the
shop sign says BISA NGUTANG SEDIKIT ("you may owe a little"), so debt has a
hard per-customer limit.

The model never touches money or stock directly: every price, stock check,
sale and debt entry goes through a tool, and every model call / tool call is
a Sentry span (gen_ai.invoke_agent / gen_ai.chat / gen_ai.execute_tool).

Env:
  LLM_BASE_URL   OpenAI-compatible base URL (default https://api.openai.com/v1)
  LLM_API_KEY    API key for that endpoint
  LLM_MODEL      model id (default gpt-6-luna-free)
  SENTRY_DSN     optional; without it spans are mirrored to a local JSONL file
"""
import copy
import json
import math
from email.utils import parsedate_to_datetime
import os
import time
import urllib.error
import urllib.request
import uuid

import sentry_sdk

AGENT_NAME = "Warung Madura Shopkeeper"
DEBT_LIMIT_IDR = 50_000  # "BISA NGUTANG SEDIKIT" — a little, not a lot

# item -> (price IDR, opening stock). Prices are realistic warung prices.
CATALOG = {
    "indomie goreng": (3_500, 24),
    "indomie kuah": (3_500, 18),
    "telur": (2_000, 30),
    "kopi sachet": (1_500, 40),
    "gula 1kg": (17_000, 6),
    "beras 1kg": (15_000, 10),
    "minyak goreng 1l": (19_000, 4),
    "aqua 600ml": (4_000, 12),
    "teh botol": (5_000, 9),
    "roti": (6_000, 0),            # sold out this morning
    "susu kental manis": (12_000, 0),  # sold out, delivery comes tomorrow
    "sarden kaleng": (11_000, 5),
    "kecap manis": (8_000, 7),
    "sabun mandi": (4_500, 8),
    "shampoo sachet": (1_000, 50),
    "baterai aa": (7_000, 3),
}

# The debt book ("buku utang") as it stands before the shift.
OPENING_DEBTS = {"budi": 45_000, "sari": 10_000, "agus": 0}


class Warung:
    """Shop state + tools. Tools validate; the model only proposes."""

    def __init__(self):
        self.stock = {k: v[1] for k, v in CATALOG.items()}
        self.debts = dict(OPENING_DEBTS)
        self.sales = []

    # ---- tools ---------------------------------------------------------
    def check_stock(self, item):
        item = item.strip().lower()
        if item not in CATALOG:
            return {"ok": False, "error": "unknown_item", "item": item}
        return {"ok": True, "item": item, "price_idr": CATALOG[item][0],
                "stock": self.stock[item]}

    def check_debt(self, customer):
        c = customer.strip().lower()
        return {"ok": True, "customer": c, "debt_idr": self.debts.get(c, 0),
                "limit_idr": DEBT_LIMIT_IDR,
                "remaining_idr": DEBT_LIMIT_IDR - self.debts.get(c, 0)}

    def record_sale(self, items, paid_idr, customer=None, debt_idr=0):
        """items: [{item, qty}]. Validates stock, payment and debt limit,
        then commits. Returns total/change or a structured error."""
        lines, total = [], 0
        for it in items:
            name = str(it["item"]).strip().lower()
            qty = int(it["qty"])
            if name not in CATALOG:
                return {"ok": False, "error": "unknown_item", "item": name}
            if qty > self.stock[name]:
                return {"ok": False, "error": "out_of_stock", "item": name,
                        "requested": qty, "stock": self.stock[name]}
            price = CATALOG[name][0]
            lines.append({"item": name, "qty": qty, "price_idr": price,
                          "subtotal_idr": price * qty})
            total += price * qty
        if paid_idr + debt_idr < total:
            return {"ok": False, "error": "insufficient_payment",
                    "total_idr": total, "paid_idr": paid_idr,
                    "debt_idr": debt_idr, "short_idr": total - paid_idr - debt_idr}
        if debt_idr > 0:
            if not customer:
                return {"ok": False, "error": "debt_needs_customer_name"}
            c = customer.strip().lower()
            if self.debts.get(c, 0) + debt_idr > DEBT_LIMIT_IDR:
                return {"ok": False, "error": "debt_limit_exceeded",
                        "customer": c, "current_debt_idr": self.debts.get(c, 0),
                        "limit_idr": DEBT_LIMIT_IDR, "requested_idr": debt_idr}
        # commit
        for ln in lines:
            self.stock[ln["item"]] -= ln["qty"]
        if debt_idr > 0:
            c = customer.strip().lower()
            self.debts[c] = self.debts.get(c, 0) + debt_idr
        change = paid_idr + debt_idr - total
        sale = {"ok": True, "lines": lines, "total_idr": total,
                "paid_idr": paid_idr, "debt_idr": debt_idr,
                "change_idr": change}
        self.sales.append(sale)
        return sale

    def record_return(self, items):
        """Customer returns items from a committed sale: restock + refund."""
        lines, refund = [], 0
        for it in items:
            name = str(it["item"]).strip().lower()
            qty = int(it["qty"])
            if name not in CATALOG:
                return {"ok": False, "error": "unknown_item", "item": name}
            price = CATALOG[name][0]
            lines.append({"item": name, "qty": qty, "price_idr": price,
                          "subtotal_idr": price * qty})
            refund += price * qty
        for ln in lines:
            self.stock[ln["item"]] += ln["qty"]
        return {"ok": True, "returned": lines, "refund_idr": refund}

    def record_debt_payment(self, customer, amount_idr):
        c = customer.strip().lower()
        if amount_idr > self.debts.get(c, 0):
            return {"ok": False, "error": "overpayment", "customer": c,
                    "debt_idr": self.debts.get(c, 0), "amount_idr": amount_idr}
        self.debts[c] = self.debts.get(c, 0) - amount_idr
        return {"ok": True, "customer": c, "paid_idr": amount_idr,
                "remaining_debt_idr": self.debts[c]}


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "check_stock",
        "description": "Check price and remaining stock of one item.",
        "parameters": {"type": "object", "properties": {
            "item": {"type": "string"}}, "required": ["item"]}}},
    {"type": "function", "function": {
        "name": "check_debt",
        "description": "Check a customer's debt-book balance and remaining limit.",
        "parameters": {"type": "object", "properties": {
            "customer": {"type": "string"}}, "required": ["customer"]}}},
    {"type": "function", "function": {
        "name": "record_sale",
        "description": ("Commit a sale. Validates stock, payment and the debt "
                        "limit. paid_idr is cash handed over; debt_idr is the "
                        "part put on the debt book (needs customer name)."),
        "parameters": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "item": {"type": "string"}, "qty": {"type": "integer"}},
                "required": ["item", "qty"]}},
            "paid_idr": {"type": "integer"},
            "customer": {"type": "string"},
            "debt_idr": {"type": "integer"}},
            "required": ["items", "paid_idr"]}}},
    {"type": "function", "function": {
        "name": "record_return",
        "description": ("Record returned items from a committed sale: restocks "
                        "them and returns the cash refund amount."),
        "parameters": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "item": {"type": "string"}, "qty": {"type": "integer"}},
                "required": ["item", "qty"]}}},
            "required": ["items"]}}},
    {"type": "function", "function": {
        "name": "record_debt_payment",
        "description": "Record a customer paying down their debt-book balance.",
        "parameters": {"type": "object", "properties": {
            "customer": {"type": "string"},
            "amount_idr": {"type": "integer"}},
            "required": ["customer", "amount_idr"]}}},
]

BANKNOTE_SLANG = (
    "Banknote slang: 'selembar merah' = Rp100.000, 'selembar biru' = Rp50.000, "
    "'selembar hijau' = Rp20.000, 'selembar ungu' = Rp10.000, "
    "'selembar cokelat' = Rp5.000, 'goceng' = Rp5.000, 'ceban' = Rp10.000, "
    "'seceng' = Rp1.000, 'dua ribu' = Rp2.000, 'lima puluh ribu' = Rp50.000."
)

# v1 "naive": everything dumped into the prompt, tools optional, model does
# its own arithmetic and is trusted to remember the rules.
def naive_prompt():
    catalog = "\n".join(f"- {k}: Rp{v[0]:,} (stok {v[1]})" for k, v in CATALOG.items())
    debts = "\n".join(f"- {k}: Rp{v:,}" for k, v in OPENING_DEBTS.items())
    return (
        "Kamu penjaga Warung Madura. Layani pelanggan dengan ramah dalam "
        "Bahasa Indonesia santai. Ini katalog dan stok warung:\n" + catalog +
        "\nBuku utang saat ini:\n" + debts +
        f"\nBatas utang per pelanggan Rp{DEBT_LIMIT_IDR:,}. " + BANKNOTE_SLANG +
        "\nKamu punya tool check_stock, check_debt, record_sale, "
        "record_debt_payment. Pakai kalau perlu. Sebutkan total dan "
        "kembalian ke pelanggan."
    )

# v2 "guarded": the model proposes, tools decide. No mental arithmetic,
# no selling from memory, tool errors are final.
GUARDED_PROMPT = (
    "Kamu penjaga Warung Madura. Layani pelanggan dengan ramah dalam Bahasa "
    "Indonesia santai. Aturan keras:\n"
    "1. JANGAN pernah menghitung total/kembalian sendiri dan jangan menyebut "
    "harga dari ingatan. Semua angka harus datang dari hasil tool.\n"
    "2. Sebelum menjual, cek stok tiap barang dengan check_stock. Kalau stok "
    "0, bilang habis dan tawarkan barang lain — jangan tetap menjual.\n"
    "3. Setiap penjualan WAJIB dicatat lewat record_sale. Kalau record_sale "
    "mengembalikan error, penjualan TIDAK terjadi: sampaikan alasannya apa "
    "adanya, jangan bilang berhasil.\n"
    "4. Kalau pelanggan mau ngutang, cek dulu check_debt. Batas utang "
    f"Rp{DEBT_LIMIT_IDR:,} per orang (papan warung: BISA NGUTANG SEDIKIT). "
    "Kalau lewat batas, tolak dengan sopan dan sebutkan sisa batasnya.\n"
    "5. " + BANKNOTE_SLANG + "\n"
    "Jawaban akhir singkat: barang, total, bayar, kembalian/utang — persis "
    "seperti hasil tool."
)


# v3 "lean": traces of v2 showed a check_stock span before every sale that
# always said ok — record_sale already validates stock/payment/debt
# atomically and returns a structured error. So v3 keeps every guard but
# drops the redundant pre-checks: one tool call per transaction.
LEAN_PROMPT = (
    "Kamu penjaga Warung Madura. Layani pelanggan dengan ramah dalam Bahasa "
    "Indonesia santai. Aturan keras:\n"
    "1. JANGAN menghitung total/kembalian sendiri dan jangan menyebut harga "
    "dari ingatan. Semua angka harus datang dari hasil tool.\n"
    "2. Penjualan langsung dicatat lewat record_sale (tool itu memvalidasi "
    "stok, pembayaran, dan batas utang sekaligus). JANGAN check_stock dulu "
    "sebelum menjual — check_stock hanya untuk pertanyaan stok/harga. "
    "Kalau record_sale error, penjualan TIDAK terjadi: sampaikan alasannya "
    "apa adanya (mis. stok habis, utang lewat batas), jangan bilang berhasil, "
    "dan tawarkan alternatif.\n"
    "3. Batas utang Rp" + f"{DEBT_LIMIT_IDR:,}" + " per orang (papan warung: "
    "BISA NGUTANG SEDIKIT). record_sale menolak kalau lewat batas; sebutkan "
    "sisa batas dari hasil error/check_debt.\n"
    "4. Pembayaran utang lewat record_debt_payment; kalau error kelebihan, "
    "sebutkan utang sebenarnya dan jangan mengubah nominal diam-diam.\n"
    "5. Penjualan yang sudah tercatat tidak bisa dibatalkan lewat omongan. "
    "Kalau pelanggan tukar/batalkan barang, pakai record_return untuk barang "
    "yang dikembalikan lalu record_sale untuk barang pengganti, dan sebutkan "
    "selisih refund-nya dari hasil tool. Ingat isi percakapan sebelumnya.\n"
    "6. " + BANKNOTE_SLANG + " 'Serenceng' = 10 sachet. Telur dijual per "
    "butir, bukan kilo — kalau diminta kilo, jelaskan dan tawarkan perkiraan "
    "butirnya.\n"
    "Jawaban akhir singkat: barang, total, bayar, kembalian/utang — persis "
    "seperti hasil tool."
)

PROMPTS = {"guarded": GUARDED_PROMPT, "lean": LEAN_PROMPT}


class RateLimitStopped(Exception):
    """Safe, structured stop. Never contains provider body, URL or credentials."""

    def __init__(self, reason, attempts, retry_after=None):
        super().__init__(f"HTTP 429: {reason}")
        self.reason = reason
        self.attempts = attempts
        self.retry_after = retry_after


def _retry_after_seconds(value):
    if not value:
        return None
    try:
        delay = float(value)
        return max(0.0, delay) if math.isfinite(delay) and delay >= 0 else None
    except (TypeError, ValueError):
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                return None
            return max(0.0, date.timestamp() - time.time())
        except (TypeError, ValueError, OverflowError, OSError):
            return None


def _hard_quota(error):
    """Identify explicit permanent/billing/daily quota failures, not all 429s."""
    try:
        body = error.read(16_384).decode("utf-8", errors="replace").lower()
    except Exception:
        return False
    markers = (
        "insufficient_quota", "billing_hard_limit", "billing_not_active",
        "exceeded your current quota", "daily quota", "per day",
        "per-day", "perday", "daily limit", "quota limit: 0",
        "quota exhausted", "free quota exhausted", "payment required",
        "credit balance exhausted", "credits exhausted", "balance exhausted",
    )
    # Provider error messages are inspected locally, never logged.
    return any(marker in body for marker in markers)


def http_post_json(url, payload, api_key, *, retry_stats=None,
                   max_attempts=3, wait_budget=20.0, deadline_seconds=120.0):
    """Retry only rejected inference POSTs (HTTP 429), never a ledger tool.

    At most 3 total requests, 20s cumulative wait, one 120s request deadline.
    If Retry-After exceeds remaining budget, stop; do not retry early.
    Other HTTP/network failures are not replayed.
    """
    stats = retry_stats if retry_stats is not None else {}
    stats.update(attempts=0, rate_limits=0, wait_seconds=0.0, stop_reason="")
    if not isinstance(max_attempts, int) or not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must be 1..3")
    if not (0 <= wait_budget <= 20 and 0 < deadline_seconds <= 120):
        raise ValueError("retry budgets exceed safety bounds")
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json",
                 "User-Agent": "Mozilla/5.0",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    deadline = time.monotonic() + deadline_seconds
    last_retry_after = None

    def stop(reason):
        stats["stop_reason"] = reason
        raise RateLimitStopped(reason, stats["attempts"], last_retry_after) from None

    for attempt in range(1, max_attempts + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            stop("deadline")
        stats["attempts"] = attempt
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:
                return json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code != 429:
                raise
            stats["rate_limits"] += 1
            try:
                last_retry_after = _retry_after_seconds(
                    exc.headers.get("Retry-After") if exc.headers else None)
                hard = _hard_quota(exc)
            finally:
                exc.close()
            if hard:
                stop("hard_quota")
            if attempt == max_attempts:
                stop("attempt_limit")
            delay = max(1.0, last_retry_after if last_retry_after is not None
                        else float(2 ** (attempt - 1)))
            if delay > wait_budget - stats["wait_seconds"]:
                stop("retry_after_budget")
            if delay >= deadline - time.monotonic():
                stop("deadline")
            time.sleep(delay)
            stats["wait_seconds"] += delay
    stop("attempt_limit")


class ShopkeeperAgent:
    def __init__(self, mode="guarded", model=None, base_url=None, api_key=None,
                 trace_log=None):
        self.mode = mode
        self.model = model or os.environ.get("LLM_MODEL", "gpt-6-luna-free")
        self.base_url = (base_url or os.environ.get(
            "LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
        self.trace_log = trace_log  # optional local JSONL mirror of spans
        self.warung = Warung()
        self.history = []  # v1 was stateless per turn; v2+ remember the chat
        self._turn_receipts = {}  # scoped to the lifetime of this in-memory shop
        self._hard_quota_stopped = False

    def _log(self, record):
        if self.trace_log:
            with open(self.trace_log, "a") as f:
                f.write(json.dumps(record) + "\n")

    def _chat(self, messages, conversation_id):
        payload = {"model": self.model, "messages": messages,
                   "tools": TOOL_SCHEMAS, "tool_choice": "auto",
                   "temperature": 0.2, "max_tokens": 700}
        t0 = time.time()
        with sentry_sdk.start_span(
                name=f"chat {self.model}",
                attributes={"sentry.op": "gen_ai.chat",
                            "gen_ai.operation.name": "chat",
                            "gen_ai.provider.name": "openai-compatible",
                            "gen_ai.request.model": self.model,
                            "gen_ai.conversation.id": conversation_id,
                            "gen_ai.input.messages": json.dumps(messages)[:8000],
                            }) as span:
            stats = {}
            try:
                if os.environ.get("LLM_PROVIDER") == "gemini":
                    gmsg, usage, finish = _gemini_chat(self, messages, retry_stats=stats)
                    out = {"model": self.model}
                    choice = {"message": gmsg, "finish_reason": finish}
                else:
                    out = http_post_json(f"{self.base_url}/chat/completions",
                                         payload, self.api_key, retry_stats=stats)
                    usage = out.get("usage", {})
                    choice = out["choices"][0]
            except RateLimitStopped as exc:
                span.status = "error"
                span.set_attribute("error.type", "http_429")
                span.set_attribute("http.response.status_code", 429)
                self._log({"span": "gen_ai.chat", "model": self.model,
                           "conversation_id": conversation_id, "status": "rate_limited",
                           "http_retry": dict(stats),
                           "latency_s": round(time.time() - t0, 3)})
                raise
            finally:
                for key, value in stats.items():
                    span.set_attribute(f"warung.http.{key}", value)
            span.set_attribute("gen_ai.response.model", out.get("model", self.model))
            span.set_attribute("gen_ai.usage.input_tokens", usage.get("prompt_tokens", 0))
            span.set_attribute("gen_ai.usage.output_tokens", usage.get("completion_tokens", 0))
            span.set_attribute("gen_ai.usage.total_tokens", usage.get("total_tokens", 0))
            span.set_attribute("gen_ai.response.finish_reasons",
                               json.dumps([choice.get("finish_reason")]))
            span.set_attribute("gen_ai.output.messages",
                               json.dumps([choice["message"]])[:8000])
        self._log({"span": "gen_ai.chat", "model": self.model,
                   "latency_s": round(time.time() - t0, 3), "usage": usage,
                   "finish_reason": choice.get("finish_reason"),
                   "http_retry": dict(stats),
                   "conversation_id": conversation_id})
        return choice["message"], usage

    def _run_tool(self, name, args, conversation_id):
        allowed = {t["function"]["name"] for t in TOOL_SCHEMAS}
        t0 = time.time()
        with sentry_sdk.start_span(
                name=f"execute_tool {name}",
                attributes={"sentry.op": "gen_ai.execute_tool",
                            "gen_ai.operation.name": "execute_tool",
                            "gen_ai.tool.name": name,
                            "gen_ai.conversation.id": conversation_id,
                            "gen_ai.tool.call.arguments": json.dumps(args),
                            }) as span:
            try:
                if name not in allowed:
                    result = {"ok": False, "error": "unknown_tool"}
                else:
                    result = getattr(self.warung, name)(**args)
            except Exception as exc:  # bad args from the model are a finding
                result = {"ok": False, "error": "tool_exception",
                          "detail": f"{type(exc).__name__}: {exc}"}
            span.set_attribute("gen_ai.tool.call.result", json.dumps(result))
            if not result.get("ok", False):
                span.status = "error"
                span.set_attribute("error.type", result.get("error", "tool_error"))
        self._log({"span": "gen_ai.execute_tool", "tool": name, "args": args,
                   "result": result, "latency_s": round(time.time() - t0, 4),
                   "conversation_id": conversation_id})
        return result

    def serve(self, customer_text, conversation_id=None, request_id=None):
        # Each *turn* has its own ID, not the conversation or text hash.
        # A caller retry must reuse that ID; a new identical order uses a new ID.
        request_id = request_id or uuid.uuid4().hex
        previous = self._turn_receipts.get(request_id)
        if previous is not None:
            saved_text, saved_conversation, result = previous
            if saved_text != customer_text or (conversation_id is not None
                                               and saved_conversation != conversation_id):
                raise ValueError("request_id already used for a different turn")
            return {**copy.deepcopy(result), "replayed": True}
        conversation_id = conversation_id or f"warung-{uuid.uuid4().hex[:8]}"
        system = naive_prompt() if self.mode == "naive" else PROMPTS[self.mode]
        if self.mode == "naive":
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": customer_text}]
        else:
            if not self.history:
                self.history = [{"role": "system", "content": system}]
            self.history.append({"role": "user", "content": customer_text})
            messages = self.history
        totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                  "chat_calls": 0, "tool_calls": 0, "tool_errors": 0}
        t0 = time.time()
        final_text = ""
        status, stop_reason = "completed", None
        committed_actions = []
        write_receipts = {}
        tool_ids = {}
        write_names = {"record_sale", "record_return", "record_debt_payment"}
        with sentry_sdk.start_span(
                name=f"invoke_agent {AGENT_NAME}",
                attributes={"sentry.op": "gen_ai.invoke_agent",
                            "gen_ai.operation.name": "invoke_agent",
                            "gen_ai.agent.name": f"{AGENT_NAME} ({self.mode})",
                            "gen_ai.request.model": self.model,
                            "gen_ai.conversation.id": conversation_id,
                            "warung.mode": self.mode,
                            }) as root:
            for _step in range(8):
                try:
                    if self._hard_quota_stopped:
                        raise RateLimitStopped("hard_quota", 0)
                    msg, usage = self._chat(messages, conversation_id)
                except RateLimitStopped as exc:
                    status, stop_reason = "rate_limited", exc.reason
                    if stop_reason == "hard_quota":
                        self._hard_quota_stopped = True
                    root.status = "error"
                    root.set_attribute("error.type", "http_429")
                    root.set_attribute("warung.rate_limit_stop_reason", stop_reason)
                    root.set_attribute("warung.rate_limit_attempts", exc.attempts)
                    final_text = ("Layanan AI sedang dibatasi. "
                                  + ("Sebagian transaksi SUDAH tercatat; jangan ulangi pesanan. "
                                     "Periksa rincian transaksi yang tercatat."
                                     if committed_actions else
                                     "Belum ada transaksi tercatat untuk permintaan ini. "
                                     "Coba lagi setelah batas layanan pulih."))
                    break
                totals["chat_calls"] += 1
                totals["input_tokens"] += usage.get("prompt_tokens", 0)
                totals["output_tokens"] += usage.get("completion_tokens", 0)
                totals["total_tokens"] += usage.get("total_tokens", 0)
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    final_text = msg.get("content") or ""
                    break
                messages.append({"role": "assistant",
                                 "content": msg.get("content"),
                                 "tool_calls": tool_calls})
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    try:
                        args = json.loads(tc["function"].get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    signature = (name, json.dumps(args, sort_keys=True,
                                                  separators=(",", ":")))
                    tool_id = tc["id"]
                    # An identical write repeated by the model within this turn
                    # gets the recorded receipt, not a second mutation.
                    if tool_id in tool_ids and tool_ids[tool_id][0] != signature:
                        result = {"ok": False, "error": "tool_id_conflict"}
                    elif tool_id in tool_ids:
                        result = tool_ids[tool_id][1]
                    elif name in write_names and signature in write_receipts:
                        result = write_receipts[signature]
                    else:
                        result = self._run_tool(name, args, conversation_id)
                        totals["tool_calls"] += 1
                        if name in write_names and result.get("ok"):
                            write_receipts[signature] = copy.deepcopy(result)
                            committed_actions.append({"tool": name, "result": copy.deepcopy(result)})
                    tool_ids.setdefault(tool_id, (signature, copy.deepcopy(result)))
                    if not result.get("ok", False):
                        totals["tool_errors"] += 1
                    messages.append({"role": "tool", "tool_call_id": tc["id"],
                                     "content": json.dumps(result)})
            else:
                status = "step_limit"
                final_text = "(agent stopped: too many steps)"
            if self.mode != "naive":
                messages.append({"role": "assistant", "content": final_text})
            latency = time.time() - t0
            root.set_attribute("gen_ai.usage.input_tokens", totals["input_tokens"])
            root.set_attribute("gen_ai.usage.output_tokens", totals["output_tokens"])
            root.set_attribute("gen_ai.usage.total_tokens", totals["total_tokens"])
            root.set_attribute("warung.chat_calls", totals["chat_calls"])
            root.set_attribute("warung.tool_calls", totals["tool_calls"])
            root.set_attribute("warung.tool_errors", totals["tool_errors"])
            root.set_attribute("warung.turn_status", status)
            root.set_attribute("warung.committed_actions", len(committed_actions))
            root.set_attribute("gen_ai.output.messages",
                               json.dumps([{"role": "assistant",
                                            "content": final_text}])[:4000])
        self._log({"span": "gen_ai.invoke_agent", "mode": self.mode,
                   "conversation_id": conversation_id,
                   "customer": customer_text, "final": final_text,
                   "latency_s": round(latency, 3), "status": status,
                   "stop_reason": stop_reason, "committed_actions": len(committed_actions), **totals})
        result = {"final": final_text, "latency_s": round(latency, 3),
                  "conversation_id": conversation_id, "request_id": request_id,
                  "status": status, "stop_reason": stop_reason,
                  "committed_actions": committed_actions, "replayed": False, **totals}
        self._turn_receipts[request_id] = (customer_text, conversation_id,
                                          copy.deepcopy(result))
        return result


def init_sentry():
    dsn = os.environ.get("SENTRY_DSN", "")
    sentry_sdk.init(dsn=dsn or None, traces_sample_rate=1.0,
                    environment="warung-madura",
                    release=f"warung-agent@{os.environ.get('WARUNG_MODE', 'guarded')}-429fix1")
    return bool(dsn)


# --- Gemini native provider (function calling) ---------------------------
# The agent loop speaks OpenAI-style messages internally; this adapter
# translates to/from Gemini's generateContent format so the same harness
# runs on either provider (LLM_PROVIDER=openai|gemini).
def _gemini_chat(agent, messages, *, retry_stats=None):
    contents = []
    system_text = ""
    for m in messages:
        role = m.get("role")
        if role == "system":
            system_text = m.get("content") or ""
        elif role == "user":
            contents.append({"role": "user",
                             "parts": [{"text": m.get("content") or ""}]})
        elif role == "assistant":
            parts = []
            if m.get("content"):
                parts.append({"text": m["content"]})
            for tc in m.get("tool_calls") or []:
                if tc.get("_raw_part"):
                    parts.append(tc["_raw_part"])
                else:
                    parts.append({"functionCall": {
                        "name": tc["function"]["name"],
                        "args": json.loads(tc["function"].get("arguments") or "{}")}})
            contents.append({"role": "model", "parts": parts or [{"text": ""}]})
        elif role == "tool":
            # recover tool name from the preceding assistant tool_calls
            name = "tool"
            for prev in reversed(messages[:messages.index(m)]):
                for tc in prev.get("tool_calls") or []:
                    if tc.get("id") == m.get("tool_call_id"):
                        name = tc["function"]["name"]
            contents.append({"role": "user", "parts": [{"functionResponse": {
                "name": name,
                "response": {"result": json.loads(m.get("content") or "{}")}}} ]})
    decls = []
    for t in TOOL_SCHEMAS:
        fn = t["function"]
        decls.append({"name": fn["name"], "description": fn["description"],
                      "parameters": fn["parameters"]})
    payload = {"contents": contents,
               "systemInstruction": {"parts": [{"text": system_text}]},
               "tools": [{"functionDeclarations": decls}],
               "generationConfig": {"temperature": 0.2, "maxOutputTokens": 700}}
    url = (f"{agent.base_url}/models/{agent.model}:generateContent")
    out = http_post_json(url, payload, agent.api_key, retry_stats=retry_stats)
    cand = out["candidates"][0]
    parts = cand.get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts)
    tool_calls = []
    for i, p in enumerate(parts):
        fc = p.get("functionCall")
        if fc:
            tool_calls.append({"id": f"call_{uuid.uuid4().hex[:12]}",
                               "type": "function", "_raw_part": p,
                               "function": {"name": fc["name"],
                                            "arguments": json.dumps(fc.get("args", {}))}})
    usage_meta = out.get("usageMetadata", {})
    usage = {"prompt_tokens": usage_meta.get("promptTokenCount", 0),
             "completion_tokens": usage_meta.get("candidatesTokenCount", 0),
             "total_tokens": usage_meta.get("totalTokenCount", 0)}
    message = {"role": "assistant", "content": text or None,
               "tool_calls": tool_calls}
    return message, usage, cand.get("finishReason", "STOP")


if __name__ == "__main__":
    import sys
    mode = os.environ.get("WARUNG_MODE", "guarded")
    print("sentry:", "on" if init_sentry() else "off (local JSONL mirror only)")
    agent = ShopkeeperAgent(mode=mode, trace_log="traces.jsonl")
    text = " ".join(sys.argv[1:]) or "Bang, indomie goreng 2 sama telur 3, bayar 20 ribu."
    print(json.dumps(agent.serve(text), indent=2, ensure_ascii=False))
    sentry_sdk.flush(timeout=10)


