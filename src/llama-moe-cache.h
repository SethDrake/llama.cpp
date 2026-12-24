#pragma once

#include "ggml-backend.h"

#include <map>
#include <memory>
#include <vector>

struct llama_model;
struct llm_graph_context;

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
    bool          weight_before_ffn; // the router weights scale the expert input
    ggml_tensor * weights;           // router weights [1, n_expert_used, n_tokens], computed before the lookup, read for the tail ratio
};

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t       il      = -1;
    ggml_tensor * slots   = nullptr; // [n_expert_used, n_tokens] slots of the selected experts in the MoE cache, nullptr if the layer does not read the cache
    ggml_tensor * cpu_ids = nullptr; // [n_expert_used, n_tokens] misses computed from the host experts, -1 for the other experts, or nullptr
};

// builds the experts selected by mm_ids up to the down projection, from the MoE cache if cached: [n_embd, n_expert_used, n_tokens]
// cur is the expert input and ids are the selected experts, for the biases and scales (see llm_graph_context::build_moe_ffn)
using llama_moe_cache_build_experts_t = ggml_tensor * (*)(ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data);

enum llama_moe_cache_scale {
    LLAMA_MOE_CACHE_SCALE_WEIGHT,
    LLAMA_MOE_CACHE_SCALE_INPUT,
    LLAMA_MOE_CACHE_SCALE_COUNT,
};

// keeps recently and repeatedly used experts of host-resident MoE layers in a device buffer
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback uploads the missing experts
class llama_moe_cache {
public:
    // backends are all the backends of the context, each GPU gets its own cache of the given size for the layers assigned to it
    // cpu_share is the share of the misses computed on the CPU instead of uploaded
    // policy 1 (LFU) uploads a miss only if it is used more often than the expert it evicts, the others go to the CPU; it needs cpu_share > 0 and ignores its value
    // device_lookup: small ubatches look up the slots on the device and copy the misses from pinned host memory there (CUDA),
    // the host replays the lookups while the next graph runs, see prepare(); falls back to the host lookup if the experts cannot be pinned
    // elastic: the banks are reserved for the whole device memory and mapped on demand (CUDA VMM), size is the initial size;
    // prepare() grows or shrinks the cache to keep a margin of free device memory, llama_moe_cache_reclaim() shrinks it
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t tail_rank, float tail_ratio, int32_t policy, bool device_lookup, bool elastic);
    ~llama_moe_cache();

    // the experts of w in the cache, nullptr if w is not cached
    ggml_tensor * get_experts(const ggml_tensor * w) const;

    // the graph of a MoE layer, built by llm_graph_context::build_moe_ffn in two steps:

    // 1. the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    //    returns no slots if the layer does not read its experts from the cache for this ubatch
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // 2. the experts of a layer with slots, from the cache and from the host experts: [n_embd, n_expert_used, n_tokens]
    // calls build synchronously; does not retain user_data
    ggml_tensor * build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
            ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const;

    // weight or input scales of w on the cache device: in cache-slot order, or a copy of the per-tensor scale
    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const;

    // must be called before each graph compute: fetches the device lookup logs of the previous graph
    void prepare();
    // must be called after each graph launch: updates the cache with the fetched logs and uploads the slot maps
    void launched();

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph);

    // for large batches: copy the experts of w that are in the cache, starting at expert e and up to expert last, to the copy dst of w
    // returns the number of experts copied, 0 if expert e is not in the cache
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // lends the device buffer of the cache on buft, e.g. to hold the experts of a layer-major prefill range,
    // nullptr if the cache has no buffer of at least size bytes on buft or it is already lent
    // the cache looks empty and must not be used until reset()
    // keep_free > 0: an elastic cache gives up its memory after the lent part, down to nothing, if less than keep_free bytes of
    // device memory would stay free; if that is not enough, the result is nullptr unless must is set
    ggml_backend_buffer_t lend(ggml_backend_buffer_type_t buft, size_t size, size_t keep_free = 0, bool must = true);

    // whether lend(buft, size) can succeed, without changing the cache
    bool can_lend(ggml_backend_buffer_type_t buft, size_t size) const;

    // the device memory that lend(buft, size) maps in addition to the memory of the cache: the unused slots of an elastic cache
    size_t lend_extra(ggml_backend_buffer_type_t buft, size_t size) const;

    // the usable size of the lent buffer, from its start: at least the size asked from lend(); an elastic cache maps only
    // this part of its reserved buffer
    size_t lent_size() const;

    // the borrower uses only the first size bytes of the lent buffer (all of lent_size() by default):
    // llama_moe_cache_reclaim() may unmap the memory after them until reset()
    void lent_use(size_t size);

    // restores the cache as it was before lend(): the experts within the first `written` bytes of the lent buffer are uploaded
    // again; the caller must have synchronized the backends that used the buffer
    void reset(size_t written = SIZE_MAX);

    // whether count_prefill() is used: the memory is lent and the cache replaces by LFU counts
    bool counts_prefill() const;

    // the experts selected in layer il for n_tokens tokens of a layer-major prefill, [n_tokens][n_used]: reset() counts them
    // as generated tokens so that the cache follows the prompt
    void count_prefill(int32_t il, const int32_t * ids, int32_t n_used, int64_t n_tokens);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    friend size_t llama_moe_cache_reclaim(ggml_backend_buffer_type_t buft, size_t bytes);

    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// shrinks the elastic MoE caches on the device of buft to free at least bytes of device memory, e.g. for an elastic kv cache
// returns the bytes freed, 0 if there is no such cache; a lent cache frees only the memory that the borrower does not use
size_t llama_moe_cache_reclaim(ggml_backend_buffer_type_t buft, size_t bytes);
