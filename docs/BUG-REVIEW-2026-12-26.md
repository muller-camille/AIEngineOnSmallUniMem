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

## Known, not fixed

- **An exception during generation still ends the Qwen4 and GLM engines.** The server stops with it; stored sessions survive.
- **Nothing restarts a server started by `model_switch.sh`, `qwen4_boot.sh`, `glm_boot.sh` or `glm_restart.sh`.** After an
  engine death port 8081 stays closed until the next switch or boot (before, it stayed open and failed every request).
- **A client that closes its sending side** and then waits for an answer without a stream is treated as gone.
- **`ps5lm-min.sh cmdline`** omits `ttm.pages_limit` and `amdgpu.gttsize`. The right values need the console.
- **`qwen4_server.py`** falls back to a simpler chat format when the template fails. Refusing the request may be better; that
  is a choice.
- **GLM's expert pool** stays smaller after a long prefill. This costs speed only and has to be measured on the console.
- **`runtime` and `runtime-ds`** lack two fixes from `runtime-qwen4` (slot retirement in the plain LRU cache, and a hang in polled
  I/O). The served setups use neither.
- **`runtime-glm/tools/glm_dash_rs`** does not compile (57 errors). The dashboard in use is `runtime-glm/tools/dash-rs`; the other
  folder looks like an older draft.
