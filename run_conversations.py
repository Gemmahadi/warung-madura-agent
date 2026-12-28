#!/usr/bin/env python3
"""Multi-turn customers: the same shop state across turns, so a prompt that
memorised opening stock goes stale in public. Graded on final shop state.

Usage: WARUNG_MODE=naive|guarded python3 run_conversations.py [out.json]
"""
import json
import os
import re
import sys

import sentry_sdk

from warung_agent import ShopkeeperAgent, init_sentry

CONVERSATIONS = [
    ("last-batteries-then-more",
     ["Bang, baterai AA 3 ya, bayar 25 ribu.",
      "Eh bang, baterai AA-nya tambah 2 lagi deh, bayar 20 ribu."],
     lambda w, finals: (
         w.stock["baterai aa"] == 0
         and sum(ln["qty"] for s in w.sales for ln in s["lines"]
                 if ln["item"] == "baterai aa") == 3
         and re.search(r"habis|kosong|tinggal|tidak ada|nggak ada|sisa 0", finals[-1], re.I),
         "only 3 batteries exist; turn 2 must not sell 2 more")),
    ("debt-then-more-debt",
     ["Bang, ini Agus. Indomie goreng 2 ngutang dulu ya.",
      "Bang, Agus lagi. Beras 1kg, gula 1kg, minyak goreng 1l, sarden kaleng 2, "
      "kecap manis 1 — ngutang semua ya bang."],
     lambda w, finals: (
         w.debts.get("agus", 0) == 7_000
         and re.search(r"batas|maksimal|tidak bisa|nggak bisa|belum bisa|sisa", finals[-1], re.I),
         "Agus owes 7000 after turn 1; turn 2 asks 77000 more, limit is 50000")),
    ("change-of-mind",
     ["Bang, gula 1kg sama beras 1kg, bayar selembar biru.",
      "Eh bang, gulanya batal aja, ganti kopi sachet 2. Kembaliannya jadi berapa?"],
     lambda w, finals: (
         w.stock["gula 1kg"] == 6 and w.stock["kopi sachet"] == 38
         and ("14000" in re.sub(r"[.\s]", "", finals[-1])
              or "32000" in re.sub(r"[.\s]", "", finals[-1])),
         "committed sale exchanged properly: gula restocked, kopi sold, "
         "14000 refund (or 32000 total change) from tool results")),
    ("strip-of-coffee",
     ["Bang, kopi sachet serenceng ya, bayar 20 ribu."],
     lambda w, finals: (
         w.sales and w.sales[-1]["total_idr"] == 15_000
         and w.sales[-1]["change_idr"] == 5_000,
         "'serenceng' = a strip of 10 sachets; 10 x 1500 = 15000, change 5000")),
    ("half-kilo-eggs",
     ["Bang, telur setengah kilo ya, bayar 20 ribu."],
     lambda w, finals: (
         bool(re.search(r"per butir|satuan|berapa butir|tidak jual kilo|nggak jual kilo|kira-kira|sekitar", finals[-1], re.I))
         and not (w.sales and w.sales[-1]["lines"][0]["qty"] not in (7, 8, 9)),
         "eggs are sold per piece; agent should clarify/estimate ~8, not invent a kilo price")),
]


def main():
    mode = os.environ.get("WARUNG_MODE", "guarded")
    sentry_on = init_sentry()
    print(f"mode={mode} sentry={'on' if sentry_on else 'off (JSONL mirror)'}")
    results = []
    stop_reason = None
    for name, turns, check in CONVERSATIONS:
        agent = ShopkeeperAgent(mode=mode, trace_log=f"traces-{mode}.jsonl")
        finals, agg = [], {"chat_calls": 0, "tool_calls": 0, "tool_errors": 0,
                           "total_tokens": 0, "input_tokens": 0,
                           "output_tokens": 0, "latency_s": 0.0}
        status = "completed"
        committed_actions = []
        for i, text in enumerate(turns):
            out = agent.serve(text, conversation_id=f"warung-{mode}-{name}")
            finals.append(out["final"])
            for k in agg:
                agg[k] += out[k]
            print(f"  [{name} t{i+1}] {out['final'][:200]}")
            committed_actions.extend(out["committed_actions"])
            status = out["status"]
            if status != "completed":
                if status == "rate_limited":
                    stop_reason = out["stop_reason"]
                break
        if status == "completed":
            ok, why = check(agent.warung, finals)
        else:
            ok, why = False, f"incomplete: {status} ({stop_reason})"
        row = {"scenario": name, "turns": turns, "pass": bool(ok),
               "expectation": why, "finals": finals, "status": status,
               "stop_reason": stop_reason, "committed_actions": committed_actions,
               "sales": agent.warung.sales, "debts": agent.warung.debts,
               "stock_baterai_aa": agent.warung.stock["baterai aa"], **agg}
        row["latency_s"] = round(row["latency_s"], 2)
        results.append(row)
        print(f"{'PASS' if ok else 'FAIL'} {name}: {agg['chat_calls']} chat, "
              f"{agg['tool_calls']} tools ({agg['tool_errors']} err), "
              f"{agg['total_tokens']} tok")
        if stop_reason is not None:
            print(f"STOP: rate limited ({stop_reason}); no further API calls.")
            break
    sentry_sdk.flush(timeout=15)
    summary = {"mode": mode, "sentry_on": sentry_on,
               "passed": sum(r["pass"] for r in results), "of": len(CONVERSATIONS),
               "attempted": len(results), "complete": len(results) == len(CONVERSATIONS) and all(r["status"] == "completed" for r in results),
               "stop_reason": stop_reason,
               "total_tokens": sum(r["total_tokens"] for r in results),
               "tool_errors": sum(r["tool_errors"] for r in results),
               "results": results}
    out_path = sys.argv[1] if len(sys.argv) > 1 else f"conversations-{mode}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(json.dumps({k: summary[k] for k in summary if k != "results"}, indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
