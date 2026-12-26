#!/usr/bin/env python3
"""qwen4_flash_decode --serve on a generated empty model with stand-in kernels: prompts, drafts and stored sessions.

Every token the empty model makes is 0, so every draft is accepted. usage: test_serve.py <build dir> [scenario ...]. Exit 77 = skipped."""
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile

BUILD = os.path.abspath(sys.argv[1])
REC, ROW, MTP = 24576, 528, 10  # kv.bin: one record per 4 tokens, 11 layers of 4 rows


class Engine:
    def __init__(self, d, *extra, fresh=True):
        self.store = os.path.join(d, "store")
        if fresh:
            shutil.rmtree(self.store, ignore_errors=True)
        os.makedirs(self.store, exist_ok=True)
        self.p = subprocess.Popen([BUILD + "/qwen4_flash_decode", "--serve", "--dir", d, "--prefix", "t", "--shaders", d + "/spv",
                                   "--max-ctx", "32768", "--kv-bits", "4", "--mtp", "--mtp-k", "3", "--mtp-gate", "0", "--kv-store", self.store, *extra],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                  env={**os.environ, "QWEN4_RES_CTX_CAP": "8192"})
        Engine.last = self.p
        assert self.line().startswith("READY")

    def line(self):
        s = self.p.stdout.readline()
        assert s, f"engine exited with {self.p.wait()}"
        return s.strip()

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def ask(self, ids, n=2, opts="t=0", fmt="%d"):
        """-> (generated tokens, prompt tokens, reused tokens)"""
        self.send(f"G n={n} {opts} stop= ids=" + ",".join(fmt % i for i in ids))
        out = []
        while True:
            s = self.line()
            if s[0] == "T":
                out.append(int(s[2:]))
            elif s[0] == "D":
                return out, int(re.search(r"prompt=(\d+)", s)[1]), int(re.search(r"reused=(\d+)", s)[1])
            else:
                assert s[0] == "P", s

    def sessions(self):
        self.send("I")  # the session is saved after the reply: wait until the engine reads commands again
        assert self.line()[0] == "I"
        return sorted(x for x in os.listdir(self.store) if x[0] == "s" and x != "spill.bin")

    def quit(self):
        self.send("Q")
        assert self.p.wait(60) == 0


def seq(k, n):
    return [(i * k) % 1900 + 1 for i in range(n)]


def prompts(d):
    e = Engine(d)
    assert e.ask(seq(7, 3000), fmt="%0400d")[1] == 3000  # a command line over 1 MiB is not cut
    a, b = seq(11, 300), seq(13, 300)
    e.ask(a, 1)
    e.ask(b)
    assert e.ask(a, 1)[2] < 300  # a stored prompt still runs its last token: the logits are another request's
    assert len(e.ask(b, opts="t=hot p=nan s=1e999")[0]) == 2  # no number: the default
    e.quit()


def draft_rows(d):
    e = Engine(d)
    ids = seq(17, 300)
    toks = ids + e.ask(ids, 41)[0]
    name = e.sessions()[-1]
    e.quit()
    kv = open(os.path.join(e.store, name, "kv.bin"), "rb").read()
    want = lambda p: ((p * 2654435761) & 0xFFFFFFFF) ^ (11 << 24)  # standin/qsa.comp
    hole = [p for p in range(len(toks) - 2) if struct.unpack_from("<I", kv, p // 4 * REC + (MTP * 4 + p % 4) * ROW)[0] != want(p)]
    assert not hole, f"MTP rows never written: {hole}"


def damaged_session(d):
    e = Engine(d)
    s = seq(7, 3000)
    full = s + e.ask(s)[0][:1]
    e.ask([9] * 300, 1)
    e.ask(s[:200], 1)  # the live state is a prefix of the next prompt
    bad = e.sessions()[0]
    os.truncate(os.path.join(e.store, bad, "kv.bin"), REC * 100)
    assert e.ask(full + [1] * 100)[2] == 0  # the whole prompt runs
    assert bad not in e.sessions()
    e.quit()


def shared_prefix(d):
    e = Engine(d)
    s = seq(7, 5000)
    a, b = s + [11] * 4000, s + [22] * 4000
    a += e.ask(a)[0][:1]
    out, _, reused = e.ask(b)
    assert reused == 4096  # starts from the other conversation's checkpoint, and leaves that conversation alone
    b += out[:1]
    assert e.ask(a + [1, 2, 3])[2] == 9001 and e.ask(b + [1, 2, 3])[2] == 9001
    assert len(e.sessions()) == 2
    e.quit()


def full_store(d):
    e = Engine(d, "--kv-store-gb", "0.25")
    for k in (3, 5, 7, 11):
        e.ask(seq(k, 600))
    cur = seq(13, 600)
    cur += e.ask(cur)[0][:1]
    name = e.sessions()[-1]
    for r in range(3):  # one conversation keeps its directory while older ones make room
        cur += [50 + r] * 300
        cur += e.ask(cur)[0][:1]
        assert e.sessions()[-1] == name, (name, e.sessions())
    e.quit()


SCENARIOS = (prompts, draft_rows, damaged_session, shared_prefix, full_store)


def main():
    tmp = tempfile.mkdtemp(prefix="serve_test_", dir=".")
    try:
        failed = 0
        for f in [globals()[x] for x in sys.argv[2:]] or SCENARIOS:
            d = os.path.abspath(os.path.join(tmp, f.__name__))
            rc = subprocess.call([BUILD + "/test_kv_decode", "--make-model", d, BUILD + "/shaders", BUILD + "/standin"], stdout=subprocess.DEVNULL)
            if rc == 77:
                return 77
            assert rc == 0
            try:
                f(d)
                print(f"{f.__name__}: OK", flush=True)
            except AssertionError as ex:
                failed += 1
                line = ex.__traceback__
                while line.tb_next:
                    line = line.tb_next
                print(f"{f.__name__}: FAIL at line {line.tb_lineno}: {ex}", flush=True)
            finally:
                Engine.last.kill()
                Engine.last.wait()
            shutil.rmtree(d)
        return 1 if failed else 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
