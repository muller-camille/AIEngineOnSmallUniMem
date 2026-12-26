"""test_servers — the three HTTP servers (ps5lm_server, glm_server, qwen4_server) against a fake engine process.

    python3 runtime/tools/test_servers.py [-v] [TestGlm[.test_...]]      # exit code != 0 on failure, < 1 minute

Standard library only: no GPU, model, tokenizers, jinja2, numpy or network (localhost ports). Each test starts the real
server program with stub modules (a byte-level tokenizer, a tiny chat template) and a fake `sudo` + engine that speak the
READY / G / T / P / D / X / V / B line protocol. PS5LM_TEST_ROOT=DIR tests another checkout.
"""
import glob
import http.client
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest

sys.dont_write_bytecode = True
ROOT = os.environ.get("PS5LM_TEST_ROOT") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

STUBS = {
    # one id per byte, the special tokens the servers use, and two tokens of several characters
    "tokenizers.py": r'''
import re
SP = {"<|im_start|>": 248045, "<|im_end|>": 248046, "<|endoftext|>": 248044, "<|user|>": 154827, "<|assistant|>": 154828,
      "<|observation|>": 154829}
INV = {v: k for k, v in SP.items()}
INV.update({1000: "The answer is ", 1001: "42 STOP more"})
class Enc:
    def __init__(self, ids): self.ids = ids
class Tokenizer:
    @staticmethod
    def from_file(path): return Tokenizer()
    def token_to_id(self, t): return SP.get(t)
    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split("(" + "|".join(map(re.escape, SP)) + ")", text):
            ids += [SP[part]] if part in SP else list(part.encode())
        return Enc(ids)
    def decode(self, ids, skip_special_tokens=False):
        return b"".join(INV[i].encode() if i in INV else bytes([i]) for i in ids).decode("utf-8", "replace")
''',
    # chat_template.jinja holds "glm" or "chatml"
    "jinja2.py": r'''
import json
class Template:
    def __init__(self, src): self.glm = src.strip() == "glm"
    def render(self, messages, tools=None, add_generation_prompt=True, **kw):
        out = []
        if any(m["role"] == "system" for m in messages[1:]) and not self.glm:
            raise ValueError("System message must be at the beginning.")
        for m in messages:
            if m["role"] == "alien":
                raise ValueError("Unexpected message role.")
            c = m.get("content") or ""
            c = c if isinstance(c, str) else "".join(p.get("text", "") for p in c)
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or tc
                c += "[CALL %s %s]" % (f["name"], json.dumps(f["arguments"], sort_keys=True))
            if m["role"] == "assistant":
                c = "<think></think>" + c
            role = "assistant" if m["role"] == "assistant" else "user"
            out.append("<|%s|>%s" % (role, c) if self.glm else "<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], c))
        if add_generation_prompt:
            out.append("<|assistant|><think>" if self.glm else "<|im_start|>assistant\n<think>")
        return "".join(out)
class Environment:
    def __init__(self, **kw): self.globals, self.filters = {}, {}
    def from_string(self, src): return Template(src)
''',
    "glm_media.py": r'''
import re
MARK_RE = re.compile("\x00")
class MediaError(ValueError): pass
class Media:
    def __init__(self, vision): self.groups = []
    def key_text(self, t): return t
    def token_text(self, t): return t, []
''',
    "qwen4_vision.py": r'''
import os, tempfile
def prepare_multimodal_inputs(msgs, tok, ids):
    fd, path = tempfile.mkstemp(prefix="vis_", dir=os.environ["FAKE_DIR"])
    os.close(fd)
    return ids, path
''',
}

LAUNCH = r'''
import importlib.util, os, sys
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.environ["FAKE_DIR"], "stubs"))
path = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location("server_under_test", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if hasattr(mod, "State") and hasattr(mod.State, "vis_dir"):
    mod.State.vis_dir = os.environ["FAKE_DIR"]
mod.main()
'''

# The prompt says what to do: "SAY:text@@" = generate text; WORDS = the two long tokens; SLOW = a token every 20 ms until
# cancelled (100 at most); DIE = two tokens, then exit; FAIL = two tokens, then the request fails. Like the C++ engines it dies on a number it cannot parse.
ENGINE = r'''
import json, os, queue, sys, threading, time
D = os.environ["FAKE_DIR"]
def log(**kw):
    with open(os.path.join(D, "engine.log"), "a") as f: f.write(json.dumps(kw) + "\n")
def out(s): print(s, flush=True)
lines = queue.Queue()
def reader():
    for l in sys.stdin: lines.put(l.strip())
    lines.put("EOF")
threading.Thread(target=reader, daemon=True).start()
def parse(line):
    kv = dict(p.split("=", 1) for p in line.split() if "=" in p)
    for k in ("t", "p", "m", "r", "pp", "fp"): float(kv[k])
    for k in ("n", "k", "s"): int(kv[k])
    ids = [int(x) for x in kv["ids"].split(",") if x]
    text = bytes(i for i in ids if i < 256).decode("utf-8", "replace")
    log(ev="G", text=text, kv={k: v for k, v in kv.items() if k != "ids"})
    stop = [int(x) for x in kv["stop"].split(",")]
    eos = 154827 if 154827 in stop else stop[0]
    if "SLOW" in text: toks = [97] * 100
    elif "WORDS" in text: toks = [1000, 1001, eos]
    elif "DIE" in text: toks = [97, 97, None]
    elif "FAIL" in text: toks = [97, 97, "fail"]
    else: toks = list(text.split("SAY:")[-1].split("@@")[0].encode()) + [eos]
    return ids, text, toks
def done(ids, n, why): return f"prompt={len(ids)} reused=0 gen={n} gen_s=0.1 prefill_s=0.1 reason={why}"
log(ev="start", pid=os.getpid())
out(f"READY max_ctx=3000 slot_ctx=3000 max_batch={os.environ.get('FAKE_BATCH', '1')} mode=resident vision=1 mtp=0")
slots = {}
while True:
    line = lines.get()
    cmd = line.split(" ")[0]
    if cmd == "EOF": sys.exit(0)
    elif cmd == "Q": log(ev="Q"); sys.exit(0)
    elif cmd == "I": out("I ctx=0")
    elif cmd == "V": out("V ok=1")
    elif cmd == "G":
        ids, text, toks = parse(line)
        if not ids: out("D " + done(ids, 0, "error")); continue
        out(f"P {len(ids)} {len(ids)}")
        n, why = 0, "stop"
        for t in toks:
            if t is None: os._exit(1)
            if t == "fail": why = "error msg=context_full"; break
            out(f"T {t}"); n += 1
            if "SLOW" in text:
                time.sleep(0.02); why = "length"
                try: x = lines.get_nowait()
                except queue.Empty: continue
                if x == "X": why = "cancel"; break
                if x in ("Q", "EOF"): sys.exit(0)
        log(ev="D", n=n, why=why)
        out("D " + done(ids, n, why))
    elif cmd == "B+":
        s = int(line.split("slot=")[1].split()[0])
        ids, text, toks = parse(line)
        slots[s] = [ids, toks, 0]
        out(f"BP {s} {len(ids)} {len(ids)}"); out("BK")
    elif cmd == "BS":
        time.sleep(0.005)
        for s, sl in list(slots.items()):
            t = sl[1][sl[2]]
            if t is None: os._exit(1)
            if t == "fail":   # the slots share one pool: every request in it fails
                for k, x in slots.items(): out(f"BD {k} " + done(x[0], x[2], "error msg=context_full"))
                slots.clear(); break
            out(f"BT {s} {t}"); sl[2] += 1
            if sl[2] == len(sl[1]):
                out(f"BD {s} " + done(sl[0], sl[2], "stop")); del slots[s]
        out("BK")
    elif cmd in ("BX", "BF"):
        s = int(line.split("slot=")[1])
        sl = slots.pop(s, None)
        if sl: log(ev="D", n=sl[2], why="cancel"); out(f"BD {s} " + done(sl[0], sl[2], "cancel"))
        out("BK")
'''


class Reply:
    def __init__(self, status, headers, raw):
        self.status, self.headers, self.raw = status, headers, raw
        self.sse = (headers.get("Content-Type") or "").startswith("text/event-stream")
        self.events = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: ") and l != "data: [DONE]"] if self.sse else []
        self.json = json.loads(raw) if not self.sse and raw else None

    def text(self):   # /v1/completions
        if self.sse:
            return "".join(c.get("text") or "" for e in self.events for c in e.get("choices", []))
        return self.json["choices"][0]["text"]


class ServerTests:
    """The tests every server passes; the subclasses say how to start it and how its model writes a tool call."""
    script = args = template = None
    batch = "1"

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="ps5lm_test_")
        self.addCleanup(shutil.rmtree, self.d, True)
        os.makedirs(self.d + "/bin")
        os.makedirs(self.d + "/stubs")
        for name, src in {**{"stubs/" + k: v for k, v in STUBS.items()}, "launch.py": LAUNCH, "chat_template.jinja": self.template,
                          "tokenizer.json": "{}", "engine": f"#!{sys.executable}\n{ENGINE}",
                          "bin/sudo": '#!/bin/sh\nwhile case "$1" in *=*) true;; *) false;; esac; do shift; done\nexec "$@"\n'}.items():
            with open(os.path.join(self.d, name), "w", encoding="utf-8") as f:
                f.write(src)
        os.chmod(self.d + "/engine", 0o755)
        os.chmod(self.d + "/bin/sudo", 0o755)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = dict(os.environ, FAKE_DIR=self.d, FAKE_BATCH=self.batch, PATH=self.d + "/bin:" + os.environ["PATH"])
        self.out = open(self.d + "/server.out", "wb")
        self.addCleanup(self.out.close)
        cmd = [sys.executable, self.d + "/launch.py", os.path.join(ROOT, self.script), "--model", self.d, "--bin", self.d + "/engine",
               "--shaders", self.d, "--port", str(self.port)] + [x.replace("DIR", self.d) for x in self.args]
        self.p = subprocess.Popen(cmd, env=env, stdout=self.out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        self.addCleanup(self.stop)
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", self.port), 1).close()
                return
            except OSError:
                if self.p.poll() is not None:
                    break
                time.sleep(0.05)
        self.fail("server did not start:\n" + open(self.d + "/server.out", errors="replace").read()[-2000:])

    def stop(self):
        self.p.kill()   # closes the engine's stdin: it quits
        self.p.wait()

    # ---- helpers
    def req(self, method, path, body=None, timeout=8):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request(method, path, body if body is None or isinstance(body, str) else json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return Reply(r.status, r.headers, r.read().decode())
        finally:
            c.close()

    def complete(self, prompt, **kw):
        return self.req("POST", "/v1/completions", {"prompt": prompt, **kw})

    def log(self, ev):
        try:
            with open(self.d + "/engine.log") as f:
                return [x for x in map(json.loads, f) if x["ev"] == ev]
        except OSError:
            return []

    def wait(self, cond, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            v = cond()
            if v:
                return v
            time.sleep(0.02)
        return cond()

    def assert_alive(self):
        r = self.complete("SAY:still here@@")
        self.assertEqual((r.status, r.text()), (200, "still here"))

    def raw_request(self, body):
        b = json.dumps(body).encode()
        return b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b

    # ---- stop strings
    def test_stream_keeps_the_text_held_for_a_stop_string(self):
        for stream in (False, True):
            r = self.complete("SAY:hello world, done.@@", stop=["\nObservation:"], stream=stream)
            self.assertEqual(r.text(), "hello world, done.", f"stream={stream}")

    def test_stream_keeps_the_text_before_a_stop_inside_a_token(self):
        for stream in (False, True):
            r = self.complete("WORDS", stop=["STOP"], stream=stream)
            self.assertEqual(r.text(), "The answer is 42 ", f"stream={stream}")

    def test_bad_stop_is_refused_and_does_not_shift_the_answers(self):
        for stop in ([["x"]], [5], {"a": 1}):
            for stream in (False, True):
                try:
                    self.assertEqual(self.complete("SAY:the other user's text@@", stop=stop, stream=stream).status, 400, stop)
                finally:
                    self.assert_alive()

    # ---- request validation
    def test_bad_sampling_is_refused_and_the_engine_lives(self):
        for k in ("temperature", "top_p", "top_k", "min_p", "repetition_penalty", "presence_penalty", "frequency_penalty", "seed"):
            for v in ('"hot"', "[1]", "{}", "NaN", "Infinity", "1e999"):
                r = self.req("POST", "/v1/completions", '{"prompt": "SAY:x@@", "%s": %s}' % (k, v))
                self.assertEqual(r.status, 400, f"{k}={v}")
        self.assert_alive()

    def test_sampling_is_clamped_and_defaults_stay(self):
        self.complete("SAY:x@@")
        self.complete("SAY:x@@", temperature=99, top_p=0, top_k=-1, min_p=2, repetition_penalty=0, presence_penalty=-9,
                      frequency_penalty=9, seed=-1)
        a, b = [x["kv"] for x in self.log("G")]
        self.assertEqual([float(a[k]) for k in "tpk"], self.defaults)
        got = [float(b[k]) for k in ("t", "p", "k", "m", "r", "pp", "fp", "s")]
        self.assertEqual(got, [4, 1e-4, 0, 1, 0.1, -2, 2, 0])

    def test_empty_or_too_long_prompt_is_400_before_the_stream(self):
        for stream in (False, True):
            for body in ({}, {"prompt": ""}, {"prompt": []}, {"prompt": [""]}, {"prompt": None}, {"prompt": "x" * 4000}):
                r = self.req("POST", "/v1/completions", {**body, "stream": stream})
                self.assertEqual((r.status, r.sse), (400, False), str(body)[:40])
        self.assertEqual(self.log("G"), [])
        self.assert_alive()

    # ---- clients that leave
    def test_non_stream_client_that_left_is_cancelled(self):
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(self.raw_request({"prompt": "SLOW"}))
        self.assertTrue(self.wait(lambda: self.log("G")))
        time.sleep(0.2)
        s.close()
        d = self.wait(lambda: self.log("D"), 8)
        self.assertEqual(d[0]["why"], "cancel", d)
        self.assertLess(d[0]["n"], 60)
        self.assert_alive()

    def test_client_that_only_finished_sending_gets_its_answer(self):
        s = socket.create_connection(("127.0.0.1", self.port), 8)
        s.sendall(self.raw_request({"prompt": "SLOW"}))
        s.shutdown(socket.SHUT_WR)
        with s.makefile("rb") as f:
            got = f.read()
        s.close()
        self.assertEqual((got.count(b"HTTP/1.1 100 Continue\r\n\r\n"), got.count(b"HTTP/1.1 200"), got.count(b"a" * 100)), (1, 1, 1), got)

    def test_pipelined_requests_are_both_answered(self):   # looking for a closed client must not eat the next request
        s = socket.create_connection(("127.0.0.1", self.port), 8)
        s.sendall(self.raw_request({"prompt": "SAY:first@@"}))
        self.wait(lambda: self.log("G"))
        s.sendall(self.raw_request({"prompt": "SAY:second@@"}))
        got = b""
        try:
            while b"second" not in got:
                b = s.recv(65536)
                if not b:
                    break
                got += b
        finally:
            s.close()
        self.assertEqual((got.count(b"HTTP/1.1 200"), b"first" in got, b"second" in got), (2, True, True))

    # ---- follow-up turns
    def chat(self, msgs, **kw):
        return self.req("POST", "/v1/chat/completions", {"model": "m", "messages": msgs, "tools": self.tools, **kw})

    tools = [{"type": "function", "function": {"name": "write", "parameters": {"type": "object", "properties": {
        "path": {"type": "string"}, "text": {"type": "string"}, "count": {"type": "integer"}}}}}]

    def test_splice_only_an_unchanged_tool_call(self):
        for stream in (False, True):
            u = {"role": "user", "content": "SAY:r</think>" + self.call(path="A.txt", count="3") + "@@"}
            r = self.chat([u], stream=stream)
            if stream:
                self.assertTrue(r.sse)
                args = "".join(tc["function"].get("arguments", "") for e in r.events for c in e["choices"]
                               for tc in c["delta"].get("tool_calls", []))
            else:
                args = r.json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            self.assertEqual(json.loads(args), {"path": "A.txt", "count": 3})
            for sent, how in ((args, "splice"), (args.replace("A.txt", "B.txt"), "render")):
                a = {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "write", "arguments": sent}}]}
                r2 = self.chat([u, a, {"role": "user", "content": "SAY:r</think>ok@@"}])
                self.assertEqual(r2.json["usage"]["ps5lm"]["prompt_from"], how, sent)
                self.assertEqual("B.txt" in self.log("G")[-1]["text"], "B.txt" in sent)

    def test_string_arguments_stay_strings(self):
        for v in ("1.10", '{"name": "x"}', "true", "[1]"):
            u = {"role": "user", "content": "SAY:r</think>" + self.call(text=v, count="3") + "@@"}
            args = self.chat([u]).json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]
            self.assertEqual(json.loads(args), {"text": v, "count": 3})

    # ---- the engine's end
    def test_engine_death_fails_everyone_and_the_server_exits(self):
        res = {}

        def go(name, prompt, **kw):
            try:
                res[name] = self.complete(prompt, **kw)
            except (OSError, http.client.HTTPException) as e:
                res[name] = e

        ts = [threading.Thread(target=go, args=a, kwargs=k) for a, k in ((("slow", "SLOW"), {}), (("die", "DIE"), {"stream": True}),
                                                                       (("q1", "DIE"), {}), (("q2", "SLOW"), {"stream": True}))]
        for t in ts:
            t.start()
            time.sleep(0.15)
        for t in ts:
            t.join(12)
        for name in ("q1", "q2", "die"):
            r = res.get(name)
            self.assertIsInstance(r, Reply, f"{name}: {r!r}")
            self.assertIn("engine exited", r.raw, name)
            self.assertTrue(r.sse or r.status == 503, f"{name}: {r.status}")
        h = self.req("GET", "/health")
        self.assertEqual((h.status, h.json["status"]), (503, "error"))
        self.assertEqual(self.p.wait(8), 1)

    def test_failed_request_is_an_error_and_the_engine_lives(self):
        r = self.complete("FAIL")
        self.assertEqual(r.status, 500, r.raw)
        self.assertIn("context full", r.raw)
        r = self.complete("FAIL", stream=True)
        self.assertIn("context full", r.raw)
        self.assert_alive()
        self.assertEqual(len(self.log("start")), 1)

    def test_idle_engine_death_shows_in_health(self):
        self.assertEqual(self.req("GET", "/health").status, 200)
        os.kill(self.log("start")[0]["pid"], signal.SIGKILL)
        time.sleep(0.3)
        self.assertEqual(self.req("GET", "/health").status, 503)
        self.assertEqual(self.p.wait(8), 1)

    def test_sigterm_quits_the_engine_and_exits_0(self):
        self.assert_alive()
        self.p.send_signal(signal.SIGTERM)
        self.assertEqual(self.p.wait(8), 0)
        self.assertTrue(self.wait(lambda: self.log("Q")))


def xml_call(**args):
    return "<tool_call>\n<function=write>\n" + "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items()) + "</function>\n</tool_call>"


class TestPs5lm(ServerTests, unittest.TestCase):
    script, template, args = "runtime/tools/ps5lm_server.py", "chatml", []
    defaults = [0, 1, 0]
    call = staticmethod(xml_call)


class TestGlm(ServerTests, unittest.TestCase):
    script, template, args = "runtime-glm/tools/glm_server.py", "glm", ["--pack-dir", "DIR", "--engine-args", ""]
    defaults = [1, 0.95, 0]

    @staticmethod
    def call(**args):
        return "<tool_call>write" + "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args.items()) + "</tool_call>"


class TestQwen4(ServerTests, unittest.TestCase):
    script, template, args = "runtime-qwen4/tools/qwen4_server.py", "chatml", ["--pack-dir", "DIR"]
    defaults = [1, 0.95, 20]
    call = staticmethod(xml_call)
    image = [{"role": "user", "content": [{"type": "text", "text": "SAY:r</think>ok@@"}, {"type": "image_url", "image_url": {"url": "data:,"}}]}]

    def vis(self):
        return glob.glob(self.d + "/vis_*")

    def test_image_patch_file_is_always_removed(self):
        self.assertEqual(self.chat(self.image).status, 200)
        self.assertEqual(self.chat(self.image, temperature="hot").status, 400)
        self.assertEqual(self.vis(), [])
        # cancelled while queued: the engine never sees it
        slow = socket.create_connection(("127.0.0.1", self.port))
        slow.sendall(self.raw_request({"prompt": "SLOW"}))
        self.assertTrue(self.wait(lambda: self.log("G")[1:]))
        b = json.dumps({"messages": self.image}).encode()
        s = socket.create_connection(("127.0.0.1", self.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        self.assertTrue(self.wait(self.vis))
        s.close()
        time.sleep(0.1)
        slow.close()
        self.assertTrue(self.wait(lambda: not self.vis(), 8), self.vis())

    def test_template_error_is_400_and_never_drops_the_tools(self):
        r = self.chat([{"role": "alien", "content": "SAY:r</think>ok@@"}])
        self.assertEqual(r.status, 400, r.raw)
        self.assertIn("Unexpected message role.", r.raw)
        self.assertEqual(self.log("G"), [])
        # the note of tool_choice is a late system message: the template refuses it there, the request must still work
        tools = [{"type": "function", "function": {"name": "write", "parameters": {"properties": {"a": {"type": "string"}}}}}]
        first = {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {"name": "write", "arguments": "{}"}}]}
        u = {"role": "user", "content": "SAY:r</think>" + xml_call(a="x") + "@@"}
        r = self.req("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}, first, u], "tools": tools, "tool_choice": "required"})
        self.assertEqual(r.status, 200, r.raw)
        self.assertEqual(r.json["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "write")
        self.assertIn("[CALL write {}]", self.log("G")[-1]["text"])

    def test_nullable_string_arguments(self):
        tools = [{"type": "function", "function": {"name": "write", "parameters": {"properties": {
            "a": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "b": {"type": ["string", "null"]}}}}}]
        u = {"role": "user", "content": "SAY:r</think>" + xml_call(a="1.10", b="null", c="1.5") + "@@"}
        r = self.req("POST", "/v1/chat/completions", {"messages": [u], "tools": tools})
        self.assertEqual(json.loads(r.json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]), {"a": "1.10", "b": None, "c": 1.5})


class TestQwen4Batch(TestQwen4):
    batch = "4"

    def test_batched_requests_get_their_own_text(self):
        res = {}
        ts = [threading.Thread(target=lambda i=i: res.update({i: self.complete(f"SAY:answer {i} " + "x" * 50 + "@@").text()})) for i in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(10)
        self.assertEqual(res, {i: f"answer {i} " + "x" * 50 for i in range(6)})


class TestKeepServing(unittest.TestCase):
    """scripts/console/keep_serving.sh: what is started again and what is not."""

    def setUp(self):
        self.d = tempfile.mkdtemp(prefix="ps5lm_keep_")
        self.addCleanup(shutil.rmtree, self.d, True)
        with open(self.d + "/sudo", "w") as f:   # must not touch this machine
            f.write("#!/bin/sh\nexit 1\n")
        os.chmod(self.d + "/sudo", 0o755)

    def start(self, cmd, delay="0"):
        env = dict(os.environ, KEEP_SERVING_DELAY=delay, PATH=self.d + ":" + os.environ["PATH"])
        p = subprocess.Popen(["bash", os.path.join(ROOT, "scripts/console/keep_serving.sh"), "bash", "-c", f"echo x >> {self.d}/n; {cmd}"],
                             env=env, stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p

    def starts(self):
        try:
            with open(self.d + "/n") as f:
                return len(f.readlines())
        except OSError:
            return 0

    def test_failures_are_retried_three_times(self):
        p = self.start("exit 1")
        self.assertEqual((p.wait(20), self.starts()), (1, 3))

    def test_recovers(self):
        p = self.start(f"[ -e {self.d}/up ] && exit 0; touch {self.d}/up; kill -KILL $$")
        self.assertEqual((p.wait(20), self.starts()), (0, 2))

    def test_intended_ends_are_final(self):
        for cmd, rc in (("exit 0", 0), ("exit 2", 2), ("kill -TERM $$", 143)):
            n = self.starts()
            self.assertEqual((self.start(cmd).wait(20), self.starts()), (rc, n + 1), cmd)

    def test_stopped_while_it_waits(self):   # what model_switch.sh does first
        p = self.start("exit 1", "2")
        for _ in range(100):
            if self.starts():
                break
            time.sleep(0.05)
        time.sleep(0.3)
        p.terminate()
        self.assertEqual(p.wait(5), -signal.SIGTERM)
        time.sleep(2.2)
        self.assertEqual(self.starts(), 1)


class TestDashEffort(unittest.TestCase):
    """A dashboard must not change what an effort the server understands means."""

    def load(self, path, name):
        spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_effort(self):
        d = tempfile.mkdtemp(prefix="ps5lm_test_")
        self.addCleanup(shutil.rmtree, d, True)
        for name, src in STUBS.items():
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(src)
        sys.path.insert(0, d)
        self.addCleanup(sys.path.remove, d)
        srv = {"runtime": self.load(TestPs5lm.script, "t_ps5lm"), "runtime-glm": self.load(TestGlm.script, "t_glm"),
               "runtime-qwen4": self.load(TestQwen4.script, "t_qwen4")}
        srv["runtime"].State.thinking_default = True
        resolve = {"runtime": lambda b: srv["runtime"].thinking_options(b, False), "runtime-glm": lambda b: srv["runtime-glm"].thinking_options(b, False),
                   "runtime-qwen4": srv["runtime-qwen4"]._resolve_effort}
        page = {"runtime": ("low", "medium", "xhigh"), "runtime-glm": ("low", "high", "max"), "runtime-qwen4": ("off", "low", "high", "xhigh")}
        for rt, path in (("runtime", "runtime/tools/ps5lm_dash.py"), ("runtime-glm", "runtime-glm/tools/glm_dash.py"),
                         ("runtime-qwen4", "runtime-qwen4/tools/qwen4_dash.py")):
            dash = self.load(path, "t_dash_" + rt)
            for e in ("none", "off", "disabled", "false", "no", "max", "maximum", "xhigh", "high", "medium", "default", "normal",
                      "low", "minimal", "min", "HIGH", *page[rt]):
                body = {"reasoning_effort": e}
                dash.normalize_effort(body)
                self.assertEqual(resolve[rt](body), resolve[rt]({"reasoning_effort": e}), f"{path}: {e}")
            body = {"reasoning_effort": "weird"}   # what the server would refuse still becomes a usable value
            self.assertTrue(dash.normalize_effort(body))
            resolve[rt](body)


if __name__ == "__main__":
    unittest.main()
