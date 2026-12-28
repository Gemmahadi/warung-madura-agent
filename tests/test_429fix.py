"""Offline fault injection. Real SDK; no credentials, no network inference."""
import contextlib
import datetime as dt
import email.message
import email.utils
import io
from http.server import BaseHTTPRequestHandler, HTTPServer
import threading
import json
import os
import pathlib
import sys
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import warung_agent as w
import run_eval
import run_conversations

URL = "https://example.invalid/v1/chat/completions"
PAYLOAD = {"model": "fixture", "messages": []}
USAGE = {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}


def error(code=429, retry_after=None, body="rate_limit_exceeded"):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return HTTPError(URL, code, "fixture", headers, io.BytesIO(body.encode()))


def response(obj):
    return io.BytesIO(json.dumps(obj).encode())


def tool(name, args, id="tool-1"):
    return {"id": id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def answer(content="", tools=None):
    return {"model": "fixture", "usage": USAGE,
            "choices": [{"message": {"content": content, "tool_calls": tools},
                         "finish_reason": "tool_calls" if tools else "stop"}]}


def sale(item="indomie goreng", qty=2, paid=10000, **kwargs):
    return {"items": [{"item": item, "qty": qty}], "paid_idr": paid, **kwargs}


class HTTPTests(unittest.TestCase):
    def test_loopback_real_http_429_then_200(self):
        requests=[]
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                requests.append(self.rfile.read(int(self.headers["Content-Length"])))
                self.send_response(429 if len(requests)==1 else 200)
                self.send_header("Content-Type","application/json")
                if len(requests)==1:
                    self.send_header("Retry-After","1")
                self.end_headers()
                self.wfile.write(b'{"error":"rate_limit_exceeded"}' if len(requests)==1 else b'{"ok":true}')
            def log_message(self,*args):
                pass
        with HTTPServer(("127.0.0.1",0),Handler) as server:
            thread=threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                stats={}
                with patch.object(w.time,"sleep") as sleep:
                    out=w.http_post_json(f"http://127.0.0.1:{server.server_port}/chat/completions",PAYLOAD,"",retry_stats=stats)
                self.assertEqual(out,{"ok":True})
                self.assertEqual(requests[0],requests[1])
                self.assertEqual(len(requests),2)
                self.assertEqual(stats["rate_limits"],1)
                sleep.assert_called_once_with(1.0)
            finally:
                server.shutdown();thread.join(timeout=2)

    def test_success_one_request(self):
        stats = {}
        with patch.object(w.urllib.request, "urlopen", return_value=response({"ok": 1})) as call:
            self.assertEqual(w.http_post_json(URL, PAYLOAD, "", retry_stats=stats), {"ok": 1})
        self.assertEqual(call.call_count, 1)
        self.assertEqual(stats, {"attempts": 1, "rate_limits": 0, "wait_seconds": 0.0, "stop_reason": ""})

    def test_429_then_200_same_payload(self):
        stats = {}
        with patch.object(w.urllib.request, "urlopen",
                          side_effect=[error(retry_after=2), response({"ok": 1})]) as call, patch.object(w.time, "sleep") as sleep:
            self.assertEqual(w.http_post_json(URL, PAYLOAD, "test-key", retry_stats=stats), {"ok": 1})
        sleep.assert_called_once_with(2.0)
        self.assertEqual(call.call_count, 2)
        self.assertEqual(call.call_args_list[0].args[0].data, call.call_args_list[1].args[0].data)
        self.assertEqual(stats["rate_limits"], 1)
        self.assertEqual(stats["attempts"], 2)
        self.assertEqual(stats["wait_seconds"], 2)

    def test_persistent_429_stops_at_three(self):
        with patch.object(w.urllib.request, "urlopen", side_effect=[error(), error(), error()]) as call, patch.object(w.time, "sleep") as sleep:
            with self.assertRaises(w.RateLimitStopped) as e:
                w.http_post_json(URL, PAYLOAD, "")
        self.assertEqual(e.exception.reason, "attempt_limit")
        self.assertEqual(call.call_count, 3)
        self.assertEqual([x.args[0] for x in sleep.call_args_list], [1.0, 2.0])

    def test_explicit_quota_stops_first_attempt(self):
        for body in ['{"error":{"code":"insufficient_quota"}}', "daily quota exceeded",
                     "Quota exceeded for metric: GenerateRequestsPerDay", "billing_hard_limit"]:
            with self.subTest(body=body):
                with patch.object(w.urllib.request, "urlopen", side_effect=error(body=body)) as call, patch.object(w.time, "sleep") as sleep:
                    with self.assertRaises(w.RateLimitStopped) as e:
                        w.http_post_json(URL, PAYLOAD, "test-key")
                self.assertEqual(e.exception.reason, "hard_quota")
                self.assertEqual(call.call_count, 1)
                sleep.assert_not_called()

    def test_resource_exhausted_not_necessarily_hard_quota(self):
        with patch.object(w.urllib.request, "urlopen", side_effect=[error(body='{"status":"RESOURCE_EXHAUSTED"}'), response({"ok": 1})]) as call, patch.object(w.time, "sleep"):
            self.assertEqual(w.http_post_json(URL, PAYLOAD, ""), {"ok": 1})
        self.assertEqual(call.call_count, 2)

    def test_long_retry_after_never_retries_early(self):
        with patch.object(w.urllib.request, "urlopen", side_effect=error(retry_after=60)) as call, patch.object(w.time, "sleep") as sleep:
            with self.assertRaises(w.RateLimitStopped) as e:
                w.http_post_json(URL, PAYLOAD, "")
        self.assertEqual(e.exception.reason, "retry_after_budget")
        self.assertEqual(call.call_count, 1)
        sleep.assert_not_called()

    def test_cumulative_budget(self):
        with patch.object(w.urllib.request, "urlopen", side_effect=[error(retry_after=15), error(retry_after=10)]) as call, patch.object(w.time, "sleep") as sleep:
            with self.assertRaises(w.RateLimitStopped) as e:
                w.http_post_json(URL, PAYLOAD, "")
        self.assertEqual(e.exception.reason, "retry_after_budget")
        self.assertEqual(call.call_count, 2)
        sleep.assert_called_once_with(15.0)

    def test_http_date(self):
        target = dt.datetime(2027, 1, 1, tzinfo=dt.timezone.utc)
        header = email.utils.format_datetime(target, usegmt=True)
        with patch.object(w.time, "time", return_value=target.timestamp()-5):
            self.assertEqual(w._retry_after_seconds(header), 5)
        with patch.object(w.time, "time", return_value=target.timestamp()+5):
            self.assertEqual(w._retry_after_seconds(header), 0)

    def test_malformed_headers_fallback(self):
        for value in ["garbage", "-3", "nan", "inf", ""]:
            with self.subTest(value=value):
                self.assertIsNone(w._retry_after_seconds(value))
        with patch.object(w.urllib.request, "urlopen", side_effect=[error(retry_after="garbage"), response({"ok": 1})]), patch.object(w.time, "sleep") as sleep:
            self.assertEqual(w.http_post_json(URL, PAYLOAD, ""), {"ok": 1})
        sleep.assert_called_once_with(1.0)

    def test_deadline_stops_without_wait(self):
        with patch.object(w.urllib.request, "urlopen", side_effect=error(retry_after=4)) as call, patch.object(w.time, "sleep") as sleep:
            with self.assertRaises(w.RateLimitStopped) as e:
                w.http_post_json(URL, PAYLOAD, "", deadline_seconds=3)
        self.assertEqual(e.exception.reason, "deadline")
        self.assertEqual(call.call_count, 1)
        self.assertLessEqual(call.call_args.kwargs["timeout"], 3)
        sleep.assert_not_called()

    def test_other_codes_never_retried(self):
        for code in [400, 401, 403, 500, 503]:
            with self.subTest(code=code), patch.object(w.urllib.request, "urlopen", side_effect=error(code)) as call, patch.object(w.time, "sleep") as sleep:
                with self.assertRaises(HTTPError):
                    w.http_post_json(URL, PAYLOAD, "")
                self.assertEqual(call.call_count, 1)
                sleep.assert_not_called()


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"LLM_PROVIDER": "openai", "SENTRY_DSN": ""})
        self.env.start()
        self.addCleanup(self.env.stop)
        w.init_sentry()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.log = pathlib.Path(self.temp.name)/"trace.jsonl"
        self.agent = w.ShopkeeperAgent(mode="lean", base_url="https://example.invalid/v1",
                                      api_key="", trace_log=self.log)

    def run_fixture(self, sequence, rid="turn-1", text="Pesan dua indomie"):
        with patch.object(w.urllib.request,"urlopen",side_effect=sequence) as call, patch.object(w.time,"sleep") as sleep:
            result = self.agent.serve(text,"conversation-1",request_id=rid)
        return result, call, sleep

    def test_normal_order(self):
        out, call, _ = self.run_fixture([response(answer(tools=[tool("record_sale", sale())])), response(answer("total 7000 kembali 3000"))])
        self.assertEqual(out["status"], "completed")
        self.assertEqual(out["tool_calls"],1)
        self.assertEqual(out["total_tokens"],28)
        self.assertEqual(self.agent.warung.stock["indomie goreng"],22)
        self.assertEqual(len(self.agent.warung.sales),1)
        self.assertEqual(len(out["committed_actions"]),1)
        self.assertEqual(call.call_count,2)

    def test_429_before_tool_then_success(self):
        out, call, _ = self.run_fixture([error(retry_after=1),response(answer(tools=[tool("record_sale",sale())])),response(answer("ok"))])
        self.assertEqual(out["status"],"completed")
        self.assertEqual(call.call_count,3)
        self.assertEqual(len(self.agent.warung.sales),1)
        traces = [json.loads(row) for row in self.log.read_text().splitlines()]
        self.assertEqual(traces[0]["http_retry"]["rate_limits"],1)
        self.assertEqual(traces[0]["http_retry"]["attempts"],2)

    def test_429_after_commit_retry_inference_only(self):
        out, call, _ = self.run_fixture([response(answer(tools=[tool("record_sale",sale(paid=0, customer="agus",debt_idr=7000))])),error(retry_after=1),response(answer("utang 7000"))])
        self.assertEqual(out["status"],"completed")
        self.assertEqual(call.call_count,3)
        self.assertEqual(len(self.agent.warung.sales),1)
        self.assertEqual(self.agent.warung.debts["agus"],7000)
        self.assertEqual(self.agent.warung.stock["indomie goreng"],22)
        self.assertEqual(call.call_args_list[1].args[0].data,call.call_args_list[2].args[0].data)

    def test_permanent_before_commit(self):
        out, call, _ = self.run_fixture([error(body="insufficient_quota")])
        self.assertEqual(out["status"],"rate_limited")
        self.assertEqual(out["stop_reason"],"hard_quota")
        self.assertEqual(out["committed_actions"],[])
        self.assertFalse(self.agent.warung.sales)
        self.assertEqual(call.call_count,1)
        self.assertIn("Belum ada transaksi",out["final"])

    def test_permanent_after_commit_replay_receipt(self):
        out, call, _ = self.run_fixture([response(answer(tools=[tool("record_sale",sale(paid=0,customer="agus",debt_idr=7000))])),error(body="insufficient_quota")])
        self.assertEqual(out["status"],"rate_limited")
        self.assertEqual(out["stop_reason"],"hard_quota")
        self.assertEqual(len(out["committed_actions"]),1)
        self.assertIn("SUDAH tercatat",out["final"])
        with patch.object(w.urllib.request,"urlopen",side_effect=AssertionError("network must not run")) as network:
            replay = self.agent.serve("Pesan dua indomie","conversation-1",request_id="turn-1")
        network.assert_not_called()
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["committed_actions"],out["committed_actions"])
        self.assertEqual(self.agent.warung.debts["agus"],7000)
        self.assertEqual(len(self.agent.warung.sales),1)
        self.assertEqual(call.call_count,2)
        rows = [json.loads(x) for x in self.log.read_text().splitlines()]
        self.assertEqual(rows[-1]["status"],"rate_limited")
        self.assertEqual(rows[-1]["committed_actions"],1)
        self.assertEqual(rows[-2]["http_retry"]["stop_reason"],"hard_quota")

    def test_new_identical_order_is_distinct(self):
        sequence=lambda:[response(answer(tools=[tool("record_sale",sale())])),response(answer("ok"))]
        self.run_fixture(sequence(),rid="one")
        self.run_fixture(sequence(),rid="two")
        self.assertEqual(len(self.agent.warung.sales),2)
        self.assertEqual(self.agent.warung.stock["indomie goreng"],20)

    def test_same_id_different_text_rejected(self):
        self.run_fixture([response(answer("ok"))])
        with self.assertRaises(ValueError):
            self.agent.serve("different", "conversation-1", request_id="turn-1")

    def test_repeated_write_with_new_tool_id_same_turn(self):
        args=sale()
        out,_,_=self.run_fixture([response(answer(tools=[tool("record_sale",args,"a")])),response(answer(tools=[tool("record_sale",args,"b")])),response(answer("ok"))])
        self.assertEqual(len(self.agent.warung.sales),1)
        self.assertEqual(out["tool_calls"],1)
        self.assertEqual(len(out["committed_actions"]),1)

    def test_replayed_return_and_debt_payment(self):
        self.agent.warung.record_sale(**sale())
        a={"items":[{"item":"indomie goreng","qty":1}]}
        b={"customer":"sari","amount_idr":1000}
        out,_,_=self.run_fixture([response(answer(tools=[tool("record_return",a,"ret1"),tool("record_debt_payment",b,"pay1")])),error(),response(answer(tools=[tool("record_return",a,"ret2"),tool("record_debt_payment",b,"pay2")])),response(answer("ok"))])
        self.assertEqual(self.agent.warung.stock["indomie goreng"],23)
        self.assertEqual(self.agent.warung.debts["sari"],9000)
        self.assertEqual(len(out["committed_actions"]),2)

    def test_hard_quota_circuit_stops_new_turn(self):
        self.run_fixture([error(body="insufficient_quota")],rid="one")
        with patch.object(w.urllib.request,"urlopen",side_effect=AssertionError("network must not run")) as network:
            out=self.agent.serve("new turn","conversation-1",request_id="two")
        network.assert_not_called()
        self.assertEqual(out["stop_reason"],"hard_quota")
        self.assertFalse(self.agent.warung.sales)

    def test_naive_actual_alert_path_and_guarded(self):
        for mode in ("naive","guarded"):
            with self.subTest(mode=mode):
                self.agent=w.ShopkeeperAgent(mode=mode,base_url="https://example.invalid/v1",api_key="")
                out,call,_=self.run_fixture([error(),error(),error()])
                self.assertEqual(out["status"],"rate_limited")
                self.assertEqual(out["stop_reason"],"attempt_limit")
                self.assertEqual(call.call_count,3)
                self.assertFalse(self.agent.warung.sales)

    def test_gemini_adapter_uses_retry(self):
        with patch.dict(os.environ,{"LLM_PROVIDER":"gemini"}):
            res={"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":2,"candidatesTokenCount":1,"totalTokenCount":3}}
            out,call,_=self.run_fixture([error(retry_after=1),response(res)])
        self.assertEqual(out["status"],"completed")
        self.assertEqual(out["total_tokens"],3)
        self.assertEqual(call.call_count,2)
        self.assertIn(":generateContent",call.call_args.args[0].full_url)


class SentryEnvelopeTests(unittest.TestCase):
    def test_real_sdk_local_transport_retry_and_stop_attributes(self):
        import sentry_sdk
        from sentry_sdk.transport import Transport
        class Recorder(Transport):
            def __init__(self):
                super().__init__()
                self.spans=[]
            def capture_envelope(self,envelope):
                for item in envelope.items:
                    if item.headers.get("type")=="span":
                        self.spans.extend(json.loads(item.get_bytes())["items"])
        recorder=Recorder()
        with patch.dict(os.environ,{"LLM_PROVIDER":"openai","SENTRY_DSN":""}):
            sentry_sdk.init(dsn="https://public@example.invalid/1",transport=recorder,
                            traces_sample_rate=1.0,default_integrations=False)
            try:
                agent=w.ShopkeeperAgent(mode="naive",base_url="https://example.invalid/v1",api_key="fixture-secret-not-for-logs")
                with patch.object(w.urllib.request,"urlopen",side_effect=[error(),response(answer("ok")),error(body="insufficient_quota fixture-secret-not-for-logs")]),patch.object(w.time,"sleep"):
                    agent.serve("hello","fixture-conversation",request_id="one")
                    agent.serve("hello again","fixture-conversation",request_id="two")
                sentry_sdk.flush()
            finally:
                sentry_sdk.init(dsn=None)
        def val(span,key):
            return span.get("attributes",{}).get(key,{}).get("value")
        chats=[x for x in recorder.spans if val(x,"sentry.op")=="gen_ai.chat"]
        roots=[x for x in recorder.spans if val(x,"sentry.op")=="gen_ai.invoke_agent"]
        self.assertEqual(len(chats),2)
        self.assertEqual(len(roots),2)
        first=next(x for x in chats if val(x,"warung.http.attempts")==2)
        second=next(x for x in chats if val(x,"warung.http.stop_reason")=="hard_quota")
        self.assertEqual(val(first,"warung.http.rate_limits"),1)
        self.assertEqual(val(first,"gen_ai.usage.total_tokens"),14)
        self.assertEqual(second["status"],"error")
        self.assertTrue(any(val(x,"warung.turn_status")=="rate_limited" and x["status"]=="error" for x in roots))
        self.assertNotIn("fixture-secret-not-for-logs",json.dumps(recorder.spans))


class EvalTests(unittest.TestCase):
    def test_eval_stops_on_quota_and_preserves_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=os.getcwd();os.chdir(tmp)
            try:
                with patch.dict(os.environ,{"LLM_PROVIDER":"openai","SENTRY_DSN":"","WARUNG_MODE":"lean"}), patch.object(sys,"argv",["run_eval.py","out.json"]), patch.object(w.urllib.request,"urlopen",side_effect=[response(answer(tools=[tool("record_sale",{"items":[{"item":"indomie goreng","qty":2},{"item":"telur","qty":3}],"paid_idr":20000})])),response(answer("kembali 7000")),error(body="insufficient_quota")]) as call, contextlib.redirect_stdout(io.StringIO()):
                    run_eval.main()
                data=json.loads(pathlib.Path("out.json").read_text())
                self.assertEqual(call.call_count,3)
                self.assertEqual(data["passed"],1)
                self.assertEqual(data["attempted"],2)
                self.assertEqual(data["of"],10)
                self.assertFalse(data["complete"])
                self.assertEqual(data["stop_reason"],"hard_quota")
            finally: os.chdir(old)

    def test_conversations_stop_and_do_not_grade_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            old=os.getcwd();os.chdir(tmp)
            try:
                with patch.dict(os.environ,{"LLM_PROVIDER":"openai","SENTRY_DSN":"","WARUNG_MODE":"lean"}), patch.object(sys,"argv",["run_conversations.py","out.json"]), patch.object(w.urllib.request,"urlopen",side_effect=[response(answer(tools=[tool("record_sale",sale("baterai aa",3,25000))])),response(answer("ok")),error(body="insufficient_quota")]) as call, contextlib.redirect_stdout(io.StringIO()):
                    run_conversations.main()
                data=json.loads(pathlib.Path("out.json").read_text())
                self.assertEqual(call.call_count,3)
                self.assertEqual(data["passed"],0)
                self.assertEqual(data["attempted"],1)
                self.assertEqual(data["of"],5)
                self.assertFalse(data["complete"])
                self.assertEqual(data["results"][0]["stock_baterai_aa"],0)
                self.assertEqual(len(data["results"][0]["sales"]),1)
            finally: os.chdir(old)


if __name__ == "__main__":
    unittest.main()
