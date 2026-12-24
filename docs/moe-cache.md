# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-policy {classlru,lfu}` | replacement policy (default: classlru), `lfu` needs `--moe-cache-cpu-share` > 0 |
| `--moe-tail-skip N` | skip the misses that every token selects at rank N or later: neither uploaded nor computed, they contribute zero; needs `--moe-cache-cpu-share` > 0, changes the output slightly (default: 0, off) |
| `--moe-tail-ratio T` | with `--moe-tail-skip`, skip a tail miss only if its router weight is below T times the token's top weight for every token that selects it (default: 0, skip every tail miss) |
| `--moe-cache-device-lookup` | look up the cache on the GPU for ubatches of up to 8 tokens (CUDA, experimental) |
| `--moe-cache-elastic` | size the cache to the free device memory, growing and shrinking with it; `--moe-cache-mib` is the initial size (CUDA, experimental) |
| `--kv-elastic` | map the KV cache only for the cells in use (CUDA, single stream with flash attention, experimental) |
| `--layer-major N`, `--layer-major-min-tokens N` | layer-major prefill: run N layers over all ubatches of a batch, so the host experts cross PCIe once per batch, the experts of the MTP draft layer included (qwen4exp only) |

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`, but not when they are mmap'd (the default). The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

With `--moe-cache-policy lfu` the share is not used: the cache counts how often each expert is selected, halving the counts every 10 lookups per slot so that they follow the recent routing, and once it is full a miss is uploaded only if its count beats the least used cached expert that the batch does not select by more than 2. The other misses are computed on the CPU. Rarely used experts then no longer evict frequently used ones. On a 48-layer model with 512 experts per layer and 2.4% of the experts cached, a routing trace replay raised the decode hit rate from 24.6% to 30.8% and cut the uploads by a third. The routing of such models changes within a few tokens, so a long-term popularity profile predicts it poorly: the best static set of experts hit only 12% on the same trace.

## Device lookup

With `--moe-cache-device-lookup` the host does not wait for the router of each layer. The host experts are pinned in RAM; the GPU looks up the slot map itself, runs the hits and copies the misses from pinned RAM into staging slots of the cache. A log of the misses goes back to the host, which replays it into the cache policy and uploads the fills and the new slot maps before the next graph. Without the per-layer synchronization decode went from 80 to 101.5 t/s on Qwen4-35B-A3B IQ3_XXS (RTX 5070 Ti, `-cmoe`, 5120 MiB) with the same text and perplexity.

Per-expert scales (NVFP4 `.scale` tensors, one value per expert) are pinned in one host array and staged by the lookup kernel like the experts; per-tensor scales stay as they are. If the experts cannot be pinned (memory, too many tensors per layer), the cache falls back to the host lookup and logs why.

## Elastic memory

`--moe-cache-elastic` reserves the address range of the largest cache and maps device memory into it as the free memory allows, keeping `LLAMA_MOE_CACHE_MARGIN_MIB` (default 512) free. It grows when memory frees up and gives memory back when it runs low, to an elastic KV cache (`--kv-elastic`) or other processes. After another process took memory, the cache grows again only once that memory stayed free for 10 seconds of generation. It never shrinks below the slots that a 32-token ubatch may need; if the memory is short even then, it logs a warning. Only during a layer-major prefill, which does not read the cache, it goes lower: the memory that the prefill does not need is given back and the cached experts are uploaded again after the batch. The two flags go together: on Qwen4-35B-A3B with 256K context the cache grew from 7168 to 11070 MiB and generation after a 30K prompt went from 86-91 to 97 t/s.

## Expert scales on the CPU

The CPU part (misses computed on the CPU, `-cmoe` without a cache) runs gate, up, SwiGLU and down of an expert as one fused task (`GGML_MOE_FUSE=0` turns it off). It applies the weight scales (`src[3]` of `ggml_mul_mat_id_ext`) like the unfused ops: gate and up before the SwiGLU, down after it; with input scales it leaves the ops unfused. With one token per expert the result is bit-identical to the unfused ops; with several, the unfused ops run other kernels and the perplexity differs slightly (IQ3_XXS 8x512, `-ub 8`: 3.0069 fused, 3.0187 unfused).

## Picking the arguments

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Profiling

Two environment variables print host timings when the server exits cleanly (with `--log-verbosity 4`):

- **`LLAMA_MOE_CACHE_TIMING=1`:** the copy callback of the cache for single-token batches: reading the selected experts and the router weights (`pre`), waiting for the device, the cache policy, the uploads and the slot map copy.
- **`GGML_SCHED_TIMING=1`:** per decode graph, the time spent copying split inputs (waits for the other backend included) and computing device and CPU splits; it also prints the split layout of one decode graph.
