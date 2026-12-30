# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-host-mib N` | host RAM tier in MiB between the cache and the model files, split among the GPUs like the cache (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-policy {classlru,lfu}` | replacement policy (default: classlru), `lfu` needs `--moe-cache-cpu-share` > 0 |
| `--moe-tail-skip N` | skip the misses that every token selects at rank N or later: neither uploaded nor computed, they contribute zero; needs `--moe-cache-cpu-share` > 0, changes the output slightly (default: 0, off) |
| `--moe-tail-ratio T` | with `--moe-tail-skip`, skip a tail miss only if its router weight is below T times the token's top weight for every token that selects it (default: 0, skip every tail miss) |
| `--moe-cache-device-lookup` | look up the cache on the GPU for ubatches of up to 8 tokens (CUDA, experimental) |
| `--moe-cache-elastic` | size the cache to the free device memory, growing and shrinking with it; `--moe-cache-mib` is the initial size (CUDA, experimental) |
| `--kv-elastic` | map the KV cache only for the cells in use (CUDA, single stream with flash attention, experimental) |
| `--layer-major N`, `--layer-major-min-tokens N` | layer-major prefill: run N layers over all ubatches of a batch, so the host experts cross PCIe once per batch, the experts of the MTP draft layer included (qwen4exp only) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. The tier takes its RAM from the page cache: direct I/O (see below) is used when the experts do not fit in the RAM that the tier leaves. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts.

With the CUDA backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. This is not used with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| macOS and iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

With `--moe-cache-policy lfu` the share is not used: the cache counts how often each expert is selected, halving the counts every 10 lookups per slot so that they follow the recent routing, and once it is full a miss is uploaded only if its count beats the least used cached expert that the batch does not select by more than 2. The other misses are computed on the CPU. Rarely used experts then no longer evict frequently used ones. On a 48-layer model with 512 experts per layer and 2.4% of the experts cached, a routing trace replay raised the decode hit rate from 24.6% to 30.8% and cut the uploads by a third. The routing of such models changes within a few tokens, so a long-term popularity profile predicts it poorly: the best static set of experts hit only 12% on the same trace.

## Device lookup

With `--moe-cache-device-lookup` the host does not wait for the router of each layer. The host experts are pinned in RAM; the GPU looks up the slot map itself, runs the hits and copies the misses from pinned RAM into staging slots of the cache. A log of the misses goes back to the host, which replays it into the cache policy and uploads the fills and the new slot maps before the next graph. Without the per-layer synchronization decode went from 80 to 101.5 t/s on Qwen4-35B-A3B IQ3_XXS (RTX 5070 Ti, `-cmoe`, 5120 MiB) with the same text and perplexity.

Per-expert scales (NVFP4 `.scale` tensors, one value per expert) are pinned in one host array and staged by the lookup kernel like the experts; per-tensor scales stay as they are. If the experts cannot be pinned (memory, too many tensors per layer), the cache falls back to the host lookup and logs why.

## Elastic memory

`--moe-cache-elastic` reserves the address range of the largest cache and maps device memory into it as the free memory allows, keeping `LLAMA_MOE_CACHE_MARGIN_MIB` (default 512) free. It grows when memory frees up and gives memory back when it runs low, to an elastic KV cache (`--kv-elastic`) or other processes. After another process took memory, the cache grows again only once that memory stayed free for 10 seconds of generation. It never shrinks below the slots that a 32-token ubatch may need; if the memory is short even then, it logs a warning. Only during a layer-major prefill, which does not read the cache, it goes lower: the memory that the prefill does not need is given back and the cached experts are uploaded again after the batch. The two flags go together: on Qwen4-35B-A3B with 256K context the cache grew from 7168 to 11070 MiB and generation after a 30K prompt went from 86-91 to 97 t/s.

## Expert scales on the CPU

The CPU part (misses computed on the CPU, `-cmoe` without a cache) runs gate, up, SwiGLU and down of an expert as one fused task (`GGML_MOE_FUSE=0` turns it off). It applies the weight scales (`src[3]` of `ggml_mul_mat_id_ext`) like the unfused ops: gate and up before the SwiGLU, down after it; with input scales it leaves the ops unfused. With one token per expert the result is bit-identical to the unfused ops; with several, the unfused ops run other kernels and the perplexity differs slightly (IQ3_XXS 8x512, `-ub 8`: 3.0069 fused, 3.0187 unfused).

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-host-mib` | Fit picks a host tier only for unlocked mmap (including `-lm auto` when it uses mmap) on GPUs with their own memory (not on integrated GPUs or Apple Silicon) when the host weights and buffers leave less than 4 GiB free. The tier gets the RAM left after the other host weights, host buffers, a 4 GiB reserve and, in `llama-server` and `llama-cli`, the prompt cache limit (`--cache-ram`, 8 GiB by default). A given size is kept and counts against the device cache budget on an integrated GPU or Apple Silicon. The log says when the experts are pinned or the RAM is short for the tier |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. With several devices the cache splits its size among them like the layers, by `--tensor-split` if it is given and by their free memory otherwise: the size is the largest that leaves the margin on each of them |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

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

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: do not fill the cache with whole layers, front to back, when the context is created |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size and the RAM that the host tier leaves, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
