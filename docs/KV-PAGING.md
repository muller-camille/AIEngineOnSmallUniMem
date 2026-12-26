# KV paging for the 125B engine (2026-12-26)

**State: built, off by default, never run on the console.** `--kv-page N` turns it on (before the fix in
BUG-REVIEW-2026-12-26.md it was always refused). The tests below ran on a software
Vulkan driver without the model, so correctness of the paging is tested and speed is not.

During a long reply in a long context, the K/V rows of old positions leave memory and the expert pool gets their slots
back. The rows are already in the conversation's file ([`PERSISTENT-CONTEXT.md`](PERSISTENT-CONTEXT.md)). When the QSA
indexer selects a block that is not in memory, the attention layer waits until it has been read. The answer is the same
as without paging. (With `--route-bias` the text can differ, because biased routing depends on what is in the expert pool.)

## What stays in memory

For each of the 12 trunk attention layers, with `N` = `--kv-page`:

| positions | K/V rows |
|---|---|
| `[0, N)` of the buffers | hot slots: N/4 blocks of 4 tokens, least recently selected goes first |
| `[N, cut)` | no memory; on the drive |
| `[cut, end)` | as before. `cut` = the newest 4,096 positions, or less if the drive does not have them yet |

The pooled indexer keys (64 B per position and layer) and the MTP layer's rows stay in memory. With k4v4 a paged position
frees 6,336 of 7,696 bytes: at 197k tokens and N = 16,384 about 1.1 GB, at 123k about 0.65 GB.

## How it works

1. **On** (`kvp_enter`, between two tokens): once a reply has 256 tokens and the context 65,536, pages `[N, cut)` are
   unbound. `ek_compact` copies the pages still in use out of the expert slots retired last, and those slots return to the
   pool. Pages left over from the prefill's carry buffers go back the same way.
2. **Each attention layer:** `kv_want.comp` looks up the selected blocks and lists the missing ones. `kv_fill.comp` sends
   the list to the host, waits (2 s at most, like the other gates), copies the rows into the slots the host chose and
   rewrites the selection from positions to cache rows. The attention shaders are unchanged. A layer that misses nothing
   does not involve the host.
3. **Host** (`PagerHost`, from the loop that already waits for the router): choose slots, read all blocks in one io_uring
   batch with neighbours merged, hand them over. K and V are separate runs in the file, so a block is two reads.
4. **Off** (`kvp_exit`): before a prefill chunk (64 tokens or more: its queries select blocks everywhere), a rewind, a load
   or a reset, the slots are retired again and the rows read back. Shorter appends run with paging on.

## What to expect

The estimate in [`S33-LONG-CONTEXT.md`](S33-LONG-CONTEXT.md) was +6-8% decode at 197k and nothing below 64k. It assumed
about 22 missing blocks per layer and token and one read per block. Two things here are worse than that:

- A block is two reads.
- From the churn table in [`KV-FOOTPRINT-RESEARCH.md`](KV-FOOTPRINT-RESEARCH.md) section 5, 4,096 slots (N = 16,384) should
  miss roughly 35 blocks per layer and token, 8,192 slots (N = 32,768) about 25.

So the waiting could cost a few milliseconds per verify pass and cancel much of the gain. Turning paging on and off also costs:
about 1 GB read back at 197k before the next long prefill, and the experts in the returned slots have to be
loaded. Replies of a few hundred tokens are not worth it, which is why it waits for 256. **Only a measurement can say
whether it pays.**

## Measuring it on the console

Stop the server and use a copy of a stored conversation of 100k tokens or more:

```bash
mkdir -p ~/ps5lm/sess-ab && cp -r ~/ps5lm/sessions/s000010 ~/ps5lm/sess-ab/
python3 scripts/console/kv_page_ab.py ~/ps5lm/sess-ab/s000010 1000
```

It decodes the same 1,000 tokens with exact routing, without paging and with N = 16,384 and 32,768. The md5 must be the same
in all three; `tps` and the `KV paging:` lines say whether it helps. If it does, add `--kv-page N` to `PS5LM_ARGS`.

## Flags

| flag | default | meaning |
|---|---|---|
| `--kv-page N` | 0 (off) | hot positions per layer, 12,288 to 65,536, at least `--kv-base`. Needs `--kv-store` |
| `--kv-page-min T` | 65536 | only for contexts of at least T tokens |
| `--kv-page-after T` | 256 | only once a reply has T tokens |
| `--kv-page-window T` | 4096 | newest positions that always stay |

## Tests

| test | what it checks |
|---|---|
| `test_kv_pager` | slot choice against a reference LRU, batched reads, compaction plans on random pools |
| `test_kv_pager_gpu` | both shaders with the host loop: every rewritten list entry names a row with the right bytes |
| `test_kv_paging_engine` | the engine's own code on a small pool: on, decode-like passes, growth, save, load, rewind, reset, on again. Every row is compared, and live expert slots are overwritten to show that no KV page is left in them |

The last two need a Vulkan device with sparse buffers; Mesa's lavapipe will do (`mesa-vulkan-drivers`), and CI uses it.
Not covered: the PS5's GPU-uncached mailbox memory, RADV, timing, and a real decode.
