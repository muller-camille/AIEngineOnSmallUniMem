# HorizonKV (HKV) and this engine (2026-12-26)

Question: can [HKV](https://github.com/ashhart/HKV) (v0.2.0, MIT) be used here? As a library, no: it is Python on MLX
(Apple) or PyTorch, and there is neither on the console. Its storage scheme is useful, and part of it is now in
`runtime-qwen4`. Everything below about HKV is from reading its code and receipts; nothing was run on the console.

## HKV's Qwen4 adapter next to `runtime-qwen4`

| | HKV (`qwen4_hkv.py`) | here | taken? |
|---|---|---|---|
| KV on the SSD in 4-token blocks aligned to the QSA indexer | int8, 1,032 B per position and layer | 4-bit, 528 B | already had it, at half the size |
| what stays in RAM | 512 newest tokens per layer (10 MiB) | a 185k-280k token window | no: a miss costs a stall, the window avoids most |
| reading missing blocks | sorted, adjacent blocks merged, 16 in parallel, page cache bypassed | one buffered `pread` at a time | **yes** |
| resuming a session | opens the file, reads blocks when selected | read the whole file; failed beyond the window | **yes** |
| indexer keys | on the SSD, all read at each refresh | in RAM (346 MB at 1M tokens for 10 layers) | no: 346 MB per scan is ~55 ms at 6.4 GB/s |
| decode | the selection is reused for 16 tokens | selected for every token | no: approximate (HKV reports 91-93% top-1 agreement with stock) |
| long prefill | at most 2,560 distinct blocks per chunk, the rest dropped | all selected blocks | no: approximate |
| DC-Box block bounds | GQA and MLA models only, not used for Qwen4 | - | no: QSA already selects blocks |

HKV's headline ratios (2,560x less KV memory, 1.7x decode at 1M) are against stock MLX, which keeps the whole bf16 cache
in RAM. They do not carry over to an engine that already pages a 4-bit cache.

## What changed

1. **Batched block I/O** (`kv_block_io.hpp`). The misses of one guard call go to the drive together through io_uring,
   adjacent blocks merged, with `O_DIRECT` where the filesystem allows it. `QWEN4_KV_IO=serial` restores one-at-a-time
   buffered I/O.
2. **Restore works beyond the RAM window.** `restore()` pinned every slot in one epoch, so block `res_ctx / 4` found no
   slot, the exception was swallowed, and the conversation was prefilled again from zero. Now the newest blocks fill the
   window and the older ones are cloned from `kv.bin` to `spill.bin` with `copy_file_range`, a reflink on btrfs and XFS.
3. **I/O errors** unmap the affected blocks. Before, a failed read left the slot mapped with another block's data. A
   failed restore also resets the engine.

Measured in a cloud container (virtual disk, host memory in place of GPU buffers), `tests/kv_store_bench.cpp`,
65,536 tokens with a 16,384-token window, two runs each:

| | serial | batched |
|---|---|---|
| load 22 cold blocks, median | 1.7-1.9 ms | 0.7-0.9 ms |
| load 128 | 9.2-10.3 ms | 4.1-4.2 ms |
| load 512 | 35-36 ms | 7.8-8.1 ms |
| map 65,536 stored tokens, ext4 | 0.26-0.35 s | 0.68-0.69 s |
| map 65,536 stored tokens, btrfs / XFS | - | 0.04 s / 0.03 s |

On ext4 the clone is a real copy, and direct writes wait for the drive where buffered ones return early. Spilling is
slower for the same reason: 242 ms against 135 ms for 65,536 tokens, small next to about 90 s of prefill.

To measure on the console, with the engine stopped:

```bash
cmake --build ~/ps5lm/build-qwen4 --target kv_store_bench
QWEN4_KV_IO=serial ~/ps5lm/build-qwen4/kv_store_bench ~/ps5lm && ~/ps5lm/build-qwen4/kv_store_bench ~/ps5lm
```

## Fixed: single-agent decode loaded cold blocks for one layer only

All ten QSA layers write their selection to the same `sc.idx_sel` region, and the loader read it once, after the pass. So
past the RAM window only the last layer's missing blocks were loaded, one token late; the shader skipped what the other
nine had selected. The MTP layer also got its blocks one draft late.

Now `step()`, `verify_batch()` and `mtp_step()` stop in every QSA layer between the selection and the attention, load what
that layer selected, and go on (`emit_kv_cut`). The split command buffers are recorded once. While nothing has been evicted
there is no stop, and the one-submit command buffers run as before. A verify pass loads the selections of its 2-4 tokens
together, or token by token if the window is too small to hold them.

`tests/test_kv_decode.cpp` runs the engine's own decode on a software Vulkan driver with an empty model and stand-in
kernels that count the selected rows they cannot see. The selections are pseudo-random with little overlap between layers,
which is harsher than a real conversation:

| 24,000 tokens, selected rows not in memory | before | after |
|---|---|---|
| 4,096-token window | 70-72% | 0 |
| 12,288-token window | 39-42% | 0 |

Not run on the console. There it costs one more submit and wait per QSA layer and pass, plus the reads that used to be left
out, so decode past the window will be slower. To check: a needle test beyond the window (`QWEN4_RES_CTX_CAP=16384` makes
the window small), and tok/s before and after.

## Fixed: a long prefill got its cold blocks one chunk late

`prefill_chunk()` (one agent) loaded the blocks of all layers after the chunk had run, so a block that was cold when a chunk
selected it was skipped in that chunk. If the blocks one layer selected for the whole chunk did not fit the window, the
prefill stopped with "no unpinned slot available".

Now it stops in every QSA layer like decode does (`emit_qsa_attn_pf`). If the window cannot hold the blocks of the whole
chunk, the attention runs for as many tokens at a time as it can hold. While nothing has been evicted nothing changes.
Same test, with 16-token chunks:

| 24,000 tokens, selected rows not in memory | before | after |
|---|---|---|
| 4,096-token window | stopped with the error above | 0 |
| 12,288-token window | 21% | 0 |

Not run on the console. The cost there is one more submit and wait per QSA layer and chunk, and more of both, with repeated
reads, when a chunk has to be split. A larger window or a smaller `--prefill-chunk` avoids the split.

## Fixed: several agents and a small window

Both paths loaded each layer's blocks before its attention, but not when they did not fit the window together:
`prefill_slot()` silently skipped the blocks beyond it, and `batch_step()` failed with "no unpinned slot available" (4 agents
need up to 2,056 blocks, 8,224 tokens). Now the prefill splits the chunk like `prefill_chunk()` does, and the step loads agent by agent.
`test_kv_decode` covers both with 4 conversations of 7,000 tokens.

## The 125B engine

HKV's scheme (4-token blocks, a hot set in memory, the rest on the SSD) is built for `runtime/` as an option, `--kv-page`,
without HKV's approximations: [`KV-PAGING.md`](KV-PAGING.md). Not yet run on the console.
