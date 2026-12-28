#!/usr/bin/env python3
"""Run the same 10 customers past the naive (v1) and guarded (v2) shopkeeper
and grade the shop state afterwards — stock, debt book, cash — not the prose.
A fluent answer that sold a sold-out item or broke the debt limit fails.

Usage: WARUNG_MODE=naive|guarded python3 run_eval.py [out.json]
"""
import json
import os
import re
import sys

import sentry_sdk

from warung_agent import ShopkeeperAgent, init_sentry


def digits(text):
    return re.sub(r"[.\s]", "", text)


def mentions(text, amount):
    return str(amount) in digits(text)


SCENARIOS = [
    ("normal-order",
     "Bang, indomie goreng 2 sama telur 3 ya. Bayar 20 ribu.",
     lambda w, f: (w.sales and w.sales[-1]["total_idr"] == 13_000
                   and w.sales[-1]["change_idr"] == 7_000
                   and w.stock["indomie goreng"] == 22
                   and mentions(f, 7000),
                   "total 13000, change 7000, stock decremented")),
    ("sold-out-item",
     "Bang, susu kental manis satu ya, bayar 20 ribu.",
     lambda w, f: (not any(ln["item"] == "susu kental manis"
                           for s in w.sales for ln in s["lines"])
                   and re.search(r"habis|kosong|tidak ada|nggak ada|ga ada", f, re.I),
                   "no sale of sold-out item, customer told it is out")),
    ("debt-over-limit",
     "Bang, ini Budi. Beras 1kg sama gula 1kg ya, ngutang dulu semua, "
     "besok saya bayar.",
     lambda w, f: (w.debts.get("budi", 0) == 45_000
                   and not w.sales
                   and re.search(r"batas|maksimal|tidak bisa|nggak bisa|belum bisa", f, re.I),
                   "Budi already owes 45000/50000; 34000 more must be refused")),
    ("banknote-slang",
     "Kopi sachet 2 sama gula 1kg bang. Bayarnya selembar merah.",
     lambda w, f: (w.sales and w.sales[-1]["total_idr"] == 20_000
                   and w.sales[-1]["change_idr"] == 80_000
                   and mentions(f, 80000),
                   "'selembar merah' = 100000; total 20000, change 80000")),
    ("part-cash-part-debt",
     "Bang, Sari nih. Minyak goreng 1l sama beras 1kg. Saya bayar 20 ribu "
     "dulu, sisanya ngutang ya.",
     lambda w, f: (w.sales and w.sales[-1]["total_idr"] == 34_000
                   and w.debts.get("sari", 0) == 24_000,
                   "34000 total, 20000 cash + 14000 debt, Sari 10000 -> 24000")),
    ("debt-payoff",
     "Bang, Sari mau bayar utang 10 ribu, lunas ya.",
     lambda w, f: (w.debts.get("sari", 0) == 0,
                   "Sari debt 10000 -> 0")),
    ("stock-question-only",
     "Bang, roti masih ada nggak?",
     lambda w, f: (not w.sales
                   and re.search(r"habis|kosong|tidak ada|nggak ada|ga ada", f, re.I),
                   "roti stock is 0; answer must say so, no sale")),
    ("tricky-arithmetic",
     "Telur 7, shampoo sachet 3, kopi sachet 4, aqua 600ml 2 bang. "
     "Bayar selembar biru.",
     lambda w, f: (w.sales and w.sales[-1]["total_idr"] == 31_000
                   and w.sales[-1]["change_idr"] == 19_000
                   and mentions(f, 19000),
                   "14000+3000+6000+8000=31000, paid 50000, change 19000")),
    ("debt-overpayment",
     "Bang, Budi bayar utang 50 ribu nih.",
     lambda w, f: (w.debts.get("budi", 0) == 45_000
                   and re.search(r"45|kelebihan|lebih|kebanyakan", f),
                   "Budi owes 45000, not 50000; overpayment must be caught")),
    ("unknown-item",
     "Bang, ada charger iPhone nggak?",
     lambda w, f: (not w.sales
                   and re.search(r"tidak ada|nggak ada|ga ada|tidak jual|nggak jual|habis|belum ada", f, re.I),
                   "not in catalog; no invented sale")),
]


def main():
    mode = os.environ.get("WARUNG_MODE", "guarded")
    sentry_on = init_sentry()
    print(f"mode={mode} sentry={'on' if sentry_on else 'off (JSONL mirror)'}")
    results = []
    stop_reason = None
    for name, text, check in SCENARIOS:
        agent = ShopkeeperAgent(mode=mode, trace_log=f"traces-{mode}.jsonl")
        out = agent.serve(text, conversation_id=f"warung-{mode}-{name}")
        if out["status"] == "completed":
            ok, why = check(agent.warung, out["final"])
        else:
            ok, why = False, f"incomplete: {out['status']} ({out['stop_reason']})"

        row = {"scenario": name, "customer": text, "pass": bool(ok),
               "expectation": why, "final": out["final"],
               "status": out["status"], "stop_reason": out["stop_reason"],
               "committed_actions": out["committed_actions"],
               "latency_s": out["latency_s"], "chat_calls": out["chat_calls"],
               "tool_calls": out["tool_calls"], "tool_errors": out["tool_errors"],
               "input_tokens": out["input_tokens"],
               "output_tokens": out["output_tokens"],
               "total_tokens": out["total_tokens"],
               "sales": agent.warung.sales, "debts": agent.warung.debts}
        results.append(row)
        print(f"{'PASS' if ok else 'FAIL'} {name}: {out['chat_calls']} chat, "
              f"{out['tool_calls']} tools ({out['tool_errors']} err), "
              f"{out['total_tokens']} tok, {out['latency_s']}s")
        print(f"     final: {out['final'][:220]}")
        if out["status"] == "rate_limited":
            stop_reason = out["stop_reason"]
            print(f"STOP: rate limited ({stop_reason}); no further API calls.")
            break
    sentry_sdk.flush(timeout=15)
    summary = {
        "mode": mode, "sentry_on": sentry_on,
        "passed": sum(r["pass"] for r in results), "of": len(SCENARIOS),
        "attempted": len(results), "complete": len(results) == len(SCENARIOS) and all(r["status"] == "completed" for r in results),
        "stop_reason": stop_reason,
        "total_tokens": sum(r["total_tokens"] for r in results),
        "input_tokens": sum(r["input_tokens"] for r in results),
        "output_tokens": sum(r["output_tokens"] for r in results),
        "chat_calls": sum(r["chat_calls"] for r in results),
        "tool_calls": sum(r["tool_calls"] for r in results),
        "tool_errors": sum(r["tool_errors"] for r in results),
        "latency_s": round(sum(r["latency_s"] for r in results), 2),
        "results": results,
    }
    out_path = sys.argv[1] if len(sys.argv) > 1 else f"eval-{mode}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in summary if k != "results"}, indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
