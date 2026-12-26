"""KV paging A/B on a stored conversation (docs/KV-PAGING.md; console side, stop ps5lm-server first).
    python3 kv_page_ab.py SESSION_DIR [N_GEN=1000] [-- extra flash_decode args]
Give it a COPY of a session directory in a directory of its own: the engine saves into it. Runs the server.env flags with
exact routing (deterministic), without paging and with two hot-set sizes, and prints tokens md5, tok/s and paging lines.
Env: PS5LM_BUILD (default ~/ps5lm/build14), PS5LM_MODEL (~/ps5lm/model), PAGES ("0 16384 32768").
"""
import hashlib, os, struct, subprocess, sys

args, extra = sys.argv[1:], []
if "--" in args:
    i = args.index("--")
    args, extra = args[:i], args[i + 1:]
if not args:
    sys.exit(__doc__)
sd, ngen = os.path.abspath(args[0]), int(args[1]) if len(args) > 1 else 1000
b = open(os.path.join(sd, "meta"), "rb").read()
q = 12 + struct.unpack_from("<I", b, 8)[0] + 8
nt, nc = struct.unpack_from("<II", b, q)
toks = struct.unpack_from(f"<{nt}i", b, q + 8 + 4 * nc)
print(f"conversation {sd}: {nt} tokens", flush=True)

flags = []
for line in open("/etc/ps5lm/server.env"):
    if line.startswith("PS5LM_ARGS="):
        flags = line.strip().split("=", 1)[1].split()
drop = {"--route-bias": 1, "--prefetch-max": 1, "--route-pf": 0, "--kv-store": 1, "--kv-page": 1}
keep, i = [], 0
while i < len(flags):
    if flags[i] in drop:
        i += 1 + drop[flags[i]]
        continue
    keep.append(flags[i])
    i += 1
home = os.path.expanduser("~/ps5lm")
B, M = os.environ.get("PS5LM_BUILD", home + "/build14"), os.environ.get("PS5LM_MODEL", home + "/model")
cmd = [B + "/flash_decode", "--serve", "--model", M, "--shaders", B + "/shaders", "--bits", "3", "--pool-gib", "auto", "--predict", "1",
       "--snapshots", "2", "--warm", M + "/residency_q3.txt", "--kv-store", os.path.dirname(sd)] + keep + extra
req = "G n=%d t=0 ids=%s\n" % (ngen, ",".join(map(str, toks)))
sums = set()
for page in os.environ.get("PAGES", "0 16384 32768").split():
    log = f"{home}/kv_page_ab.{page}.log"
    with open(log, "w") as err:
        p = subprocess.Popen(cmd + ["--kv-page", page], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
        out, done = [], None
        for line in p.stdout:
            if line.startswith("READY"):
                p.stdin.write(req)
                p.stdin.flush()
            elif line.startswith("T "):
                out.append(line.split()[1])
            elif line.startswith("D "):
                done = line.strip()
                p.stdin.write("Q\n")
                p.stdin.flush()
        p.wait()
    if done is None:
        sys.exit(f"--kv-page {page}: the engine ended early, see {log}")
    md5 = hashlib.md5(" ".join(out).encode()).hexdigest()[:12]
    sums.add(md5)
    print(f"--kv-page {page}: {len(out)} tokens, md5 {md5} | {done}", flush=True)
    for line in open(log):
        if line.startswith("KV paging"):
            print("   ", line.strip(), flush=True)
print("PASS: same tokens" if len(sums) == 1 else "FAIL: the tokens differ")
sys.exit(len(sums) != 1)
