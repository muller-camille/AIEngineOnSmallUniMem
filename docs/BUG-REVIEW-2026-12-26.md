# Bug review (2026-12-26)

Six read-only reviews covered the four engines, the three servers, the dashboards, the packers and the console scripts. A
finding was fixed only after the code confirmed it. **Nothing here has run on the console.** "Test" names the check that
fails on the old code and passes on the new; "read" means the fix compiles but no test reaches it.

## Qwen4 engine

| what went wrong | test |
|---|---|
| A prompt line over 1 MiB was cut, and its rest was read as another command | `test_serve.py prompts` |
| Asking a stored prompt again ran no token, so the answer began with another request's logits | `test_serve.py prompts` |
| After a draft that was accepted whole, the MTP layer's KV row of its last token was never written. The fix costs one more MTP pass each time; the effect on speed is not measured | `test_serve.py draft_rows` |
| A stored session that failed to load was reported as reused, and its missing blocks were then saved as if complete | `test_serve.py damaged_session` |
| Two conversations with the same system prompt overwrote each other's session | `test_serve.py shared_prefix` |
| With the store full, removing an old session made the engine lose track of the current one and start a copy | `test_serve.py full_store` |
| A power cut during a save left a session whose description did not match its data | `test_kv_store` |
| After a restore, the unfinished 4-token block was pooled with old positions | read |
| Sessions saved after an odd number of drafts kept the wrong hyper-connection state | read |
| A cancelled image prompt left its position shift behind | read |
| Agents started with a different n-gram history than a single conversation | read |
| `--max-ctx` under 4096 without `--kv-store` overran the buffers with several agents | read |

## 125B engine

| what went wrong | test |
|---|---|
| **`--kv-page` never turned on.** It was checked before the buffer it asks for existed. The old test made that buffer itself and so hid the bug | `test_kv_paging_engine` |
| A sampling value that is no number, or is out of range, ended the engine | server side: `test_servers.py`; engine side: read |
| `--kv-base` not a multiple of 256 broke session saving | read |
| Missing transfer barriers in the MTP head's copy (also GLM, DeepSeek) | read |

## GLM and DeepSeek engines

All read only: these engines have no test that runs without the console. They compile, now also in CI.

- GLM: long prompt lines were cut; the repetition penalty was applied once per occurrence instead of once per token; an empty
  prompt was not answered; `--mtp` with `--kv q8/q4` is now refused; `--predict` is limited to 3.
- DeepSeek: generation did not stop at `--max-ctx`.
- Session stores (also the 125B engine's): a reference was used after the list it points into had changed.
- Memory type choice (`vk.hpp`): "avoid device-local" lost against "prefer device-local", and an unwanted type could end in "no
  memory type".

## Servers, dashboards, scripts

`runtime/tools/test_servers.py` starts the real servers with a stand-in engine; 39 of its 58 tests fail on the old code. The Rust
dashboards' own tests pass. The scripts, the packers and the Anthropic-style endpoints (`/v1/messages`) have no test for their changes.

- When the engine died, the server stayed up and failed every request. Now `/health` answers 503 and the server exits non-zero.
  `ps5lm-server.service` then restarts both.
- Bad sampling values, stop lists and empty prompts get a 400.
- Text before a stop string was lost when both came in one token.
- A client that left a request without a stream kept the engine busy to the end.
- An error in the middle of an answer left the rest of it to the next request.
- An edited tool call was treated as the one the model made. Qwen4 string parameters that look like numbers or JSON stay strings.
- The dashboards changed `reasoning_effort` values the servers handle themselves.
- Dashboard web fetch: a URL with `{a,b}` or `[1-9]` made curl also call hosts that had not been checked.
- `ps5lm-min.sh on`, run twice, forgot what `off` has to bring back. `model_switch.sh glm` finds the public pack.
- Packers: a truncated download now stops them (it looped forever or left holes), and `convert_hf.py` records a shard before
  deleting it.

## Second round: what the first one had left

Checked here: the Qwen4 recovery, the slot cache, the pool return of the 125B engine, the servers and `keep_serving.sh` have tests.
The GLM engine and the polled I/O are only compiled, and the start scripts only read. Nothing has run on the console.

- **An error during a request no longer ends the engine.** The request gets an HTTP error (500, or an error event in a stream) and the
  engine goes on from an empty context; stored sessions stay. Qwen4 does this for every error except a GPU failure (all agents of a
  batch fail together, they share the KV pool); after three failures in a row it ends, to be started again. The 125B engine and GLM do it for errors raised before GPU work starts: context or
  pool full, bad token, missing image. After an error in the middle of a pass they still end, because their GPU passes wait for the
  host.
- **`scripts/console/keep_serving.sh`** starts a failed server again, with the limits of `ps5lm-server.service` (30 s between tries,
  3 starts in 15 minutes). `model_switch.sh`, `glm_restart.sh` and so the boot scripts use it, and stop it before they stop a server.
  `glm_restart.sh` is installed as a copy in `/home/steam`: copy it again.
- **A client that closes its sending side** and waits gets its answer. The server sends one `100 Continue`: a closed connection
  refuses it, a waiting client skips it. HTTP/1.0 clients still count as gone.
- **`ps5lm-min.sh cmdline`** sets `ttm.pages_limit`, `ttm.page_pool_size` and `amdgpu.gttsize` to the values `setup.sh doctor` and
  `preflight.sh` ask for.
- **`qwen4_server.py`** answers 400 with the template's message when the chat template fails, instead of dropping the tools and
  images. A system message the template refuses because it is not the first is passed as a user message.
- **GLM and the 125B engine** give expert slots back after a long prefill also when the context has grown past `--kv-base`: at the
  first decoded token, the KV pages in the way are moved.
- **Slot retirement in the plain LRU cache** (all four copies): a slot retired and returned before its first use was handed out twice.
- **Polled I/O**: `runtime` and `runtime-ds` have the fix for the hang (`--iopoll`; the served setups do not use it).

## Known, not fixed

- **`runtime-glm/tools/glm_dash_rs`** does not compile (57 errors) and nothing uses it. The dashboard in use is
  `runtime-glm/tools/dash-rs`; the other folder looks like an unfinished draft and can probably be deleted.
