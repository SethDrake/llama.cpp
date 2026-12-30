#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <unordered_map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    bool uses_kv_rows() const { return kv_rows_active; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    bool set_embeddings_layer_inp_attn(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // capture the state of a sequence in the middle of the next decode, see llama_state_seq_capture_ext()
    bool   state_seq_capture(llama_seq_id seq_id, llama_pos pos_max, llama_state_seq_flags flags);
    size_t state_seq_get_captured(uint8_t * dst, size_t size, llama_pos * pos);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    llama_test_moe_cache_borrow_info moe_cache_borrow_info(ggml_backend_dev_t dev) const;
    llama_test_moe_cache_host_info   moe_cache_host_info() const;

    size_t moe_cache_borrow_size(ggml_backend_dev_t dev) const;

    // whether this context allows sched_shared_parent, as the parent or as the child
    bool sched_shareable() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler grows to fit larger graphs, max_nodes only sizes a new one
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // reserve a small ubatch graph on a new scheduler, returns the compute buffer size it needs on each device that can lend it to the MoE cache
    std::vector<std::pair<ggml_backend_t, size_t>> moe_cache_borrow_reserve(const llama_memory_context_i * mctx);

    // ctx_parent if the scheduler can allocate its graphs in the compute buffers of the parent, see ggml_backend_sched_new_child
    llama_context * sched_shared_parent() const;

    // wait until the parent and the other children, which share the compute buffers, are done with them
    void sched_sync_family();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // elastic compute buffers (with kv_elastic): CUDA VMM buffers that reserve the worst-case graph and map memory up to the
    // peak of the graphs run; the memory above the current peak is given back when the elastic kv cache shrinks
    struct compute_vmm_fns {
        size_t                (*gran)    (ggml_backend_buffer_type_t)                = nullptr;
        ggml_backend_buffer_t (*alloc)   (ggml_backend_buffer_type_t, size_t)        = nullptr;
        bool                  (*map)     (ggml_backend_buffer_t, size_t, size_t)     = nullptr;
        void                  (*unmap)   (ggml_backend_buffer_t, size_t, size_t)     = nullptr;
        size_t                (*mapped)  (ggml_backend_buffer_t)                     = nullptr;
        size_t                (*reserved)(ggml_backend_buffer_t)                     = nullptr;
    };
    compute_vmm_fns cvmm;
    std::unordered_map<ggml_backend_buffer_t, uint64_t> cvmm_shrinks; // per buffer: llama_kv_elastic_shrinks() last seen
    size_t cvmm_last_mapped   = 0; // of the elastic compute buffer used last, bytes
    size_t cvmm_last_reserved = 0;

    bool compute_vmm_resolve(ggml_backend_buffer_type_t buft);
    static ggml_backend_buffer_t compute_vmm_alloc(ggml_backend_buffer_type_t buft, size_t size, void * user_data);
    static bool                  compute_vmm_map  (ggml_backend_buffer_t buf, size_t size, void * user_data);

    // layer-major prefill helpers, see decode()
    // whether the batch qualifies by its size and the outputs asked for
    bool lm_fits(uint32_t n_tokens_all) const;
    // whether the batch qualifies, allocating the carry and staging buffers on first use
    bool lm_prepare(uint32_t n_tokens_all);
    size_t lm_headroom(uint32_t n_tokens_all) const; // the device memory to keep free while the MoE cache memory is lent
    // checks the free device memory during a layer-major batch, see the definition
    void   lm_watch_memory(uint32_t n_tokens_all);
    // run the layer ranges before the last one over all ubatches of mctx, returns the decode() error code, 0 on success
    int  lm_run_ranges(llama_memory_context_i * mctx, uint32_t n_tokens_all, uint32_t n_outputs_all);
    // copy the host experts of layers [il_start, il_end) to the staging buffer,
    // in ring mode also place the first layers of the next range in the free memory (lm.ahead, uploaded by the caller)
    void lm_stage(int32_t il_start, int32_t il_end);

    // uploads host experts (staged copy <- experts) without paging them in: what is not in memory is read past the file cache
    void lm_upload_direct(const std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> & uploads);
    // makes room for the experts that the generation pages in after a prompt that lm_upload_direct() read
    void lm_release_experts();
    // point lm.carry at the rows of the ubatch that starts at token_offset
    void lm_set_carry(int64_t token_offset, int64_t n_tokens);
    // remove the batch from the memory after a failed layer-major batch
    void lm_seq_rm_batch();
    // copy the host experts of the MTP layer to the device for a batch of several ubatches, freed by lm_end()
    // does nothing if the free memory does not allow it: the scheduler then copies them for each ubatch
    void lm_stage_mtp(uint32_t n_tokens_all);
    // leave layer-major mode at the end of a batch
    void lm_end();
    // restores the MoE cache if lm_end() left its memory lent for the next batch,
    // called before anything but a layer-major batch uses the cache
    void lm_restore_cache();
    // a layer range graph may not use every input, add the unused ones so that the scheduler assigns them a backend
    void lm_expand_inputs(llm_graph_result * res);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    // returns true if auto flash attention was resolved to disabled
    bool resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // build the graph of a dummy ubatch of the specified size, without passing it to the scheduler
    ggml_cgraph * graph_build_reserve(uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx);

    // use the requested activation type (BF16) if the model, its devices and every op of the reserve graphs support it, else F32
    void resolve_act_type(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    // the state capture of the current decode: capture_begin() takes the request, capture_ubatch() runs after each ubatch
    // of the current layer range, capture_end() validates the result
    void capture_begin();
    void capture_ubatch(const llama_ubatch & ubatch);
    void capture_end();

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;
    bool kv_rows_active = false;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_memory_params params_mem = {}; // kept to recreate the memory if auto flash attention resolves to disabled
    llama_moe_cache_ptr moe_cache;

    // layer-major prefill (cparams.n_layer_major), see decode()
    // the layers before the last range run over all ubatches of the batch, one range at a time,
    // with the residual of each token kept in a device carry buffer and the host experts of the range staged on the device
    struct layer_major_state {
        ggml_backend_buffer_ptr carry_buf; // [n_embd, n_carry, n_batch] F32
        ggml_context_ptr        carry_ctx; // the carry view of the current ubatch
        ggml_backend_buffer_ptr stage_buf; // the host experts of one layer range, if they do not fit in the MoE cache memory
        ggml_backend_buffer_t   stage = nullptr; // the staging buffer of the current batch: stage_buf or the lent MoE cache memory
        ggml_backend_buffer_type_t stage_buft = nullptr;
        size_t                  stage_size = 0;
        bool                    stage_lent = false; // stage is the MoE cache memory, reset by lm_end()
        int64_t                 t_watch_us = 0; // the last lm_watch_memory() check
        bool                    stage_fallback = false; // stage_buf was allocated because the MoE cache could not lend, freed by lm_end()
        // the MoE cache memory still lent after a complete batch, for the next one: a long prompt takes several batches, and
        // restoring the cache between them uploads experts that the next batch overwrites; see lm_restore_cache()
        ggml_backend_buffer_t   kept = nullptr;
        bool                    kept_ring = false; // the ring_cache of the batch that left it
        bool                    complete = false;  // all ranges of the batch are computed, set by decode() for lm_end()
        ggml_context_ptr        stage_ctx; // the staged expert tensors of the current range

        std::unordered_map<const ggml_tensor *, ggml_tensor *> staged; // host experts -> staged copies

        // ring mode (stage_buf plus the lent MoE cache memory): the experts of each layer take a block of their own
        // (first fit, the layers differ in size), and the memory the current range does not use receives
        // the first layers of the next range while it computes
        struct arena {
            ggml_backend_buffer_t buf;
            char *                base;
            size_t                size;
        };
        struct block {
            int32_t ia;   // arena
            size_t  offs;
            size_t  size;
            int32_t il;   // the layer whose experts the block holds
        };
        bool                ring = false;
        // the batch runs the ring in two ranges of the lent MoE cache memory alone (no stage_buf), set per batch
        bool                ring_cache = false;
        std::vector<arena>  arenas;
        std::vector<block>  blocks;
        int32_t             n_replaced = 0; // ranges staged again from scratch because the free memory was fragmented
        ggml_context_ptr    stage_ctx_next; // the staged tensors of the next range, swapped with stage_ctx
        std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> ahead; // staged copy <- host experts, uploaded during the current range

        // host experts the page-in read from the disk, candidates for llama_lm_page_out() once their range is staged
        // only the prefetch thread uses it while it runs
        std::vector<const ggml_tensor *> paged;

        ggml_backend_buffer_ptr direct_buf;   // the read buffers of lm_upload_direct(), allocated on the first use
        size_t                  n_direct = 0; // bytes of experts read past the file cache in the current batch
        bool                    release = false; // lm_release_experts() is due before the next whole-model batch

        // the input data the first range computes for the later ones, filled while the graph inputs are set
        mutable llm_graph_lm_inputs inputs;

        int32_t       il_start = 0;
        int32_t       il_end   = -1; // < 0: the whole model, layer-major is not active
        ggml_tensor * carry    = nullptr;
        bool          off      = false; // the setup failed, layer-major stays off for this context
    };

    layer_major_state lm;

    // see state_seq_capture()
    // in layer-major mode each layer range runs over all ubatches in turn, so the state is assembled range by range:
    // every range passes the capture position once and adds the tensors of its layers
    struct state_capture {
        bool requested = false; // for the next decode
        bool active    = false; // the current decode captures
        bool done      = false; // data holds a complete state

        llama_seq_id          seq_id  = -1;
        llama_pos             pos_max = -1;
        llama_state_seq_flags flags   = 0;

        std::unique_ptr<uint8_t[]> data; // not initialized, the state may take tens of MiB
        size_t                     size = 0;

        std::vector<llama_pos> layer_pos; // the last position of the sequence in the captured state of each layer
    };

    state_capture capture;

    // LLAMA_LM_PROFILE=1: host time of the ubatch phases (the compute is synchronized), [0] whole-model graphs, [1] layer range graphs
    struct ubatch_profile {
        int64_t n = 0, n_built = 0, n_splits = 0, n_nodes = 0;
        int64_t t_apply_us = 0, t_build_us = 0, t_alloc_us = 0, t_inputs_us = 0, t_compute_us = 0, t_rewind_us = 0;
        std::map<std::string, int64_t> t_input_us; // by input class
        std::map<int32_t, int64_t>     t_range_us; // compute by the first layer of the range
    };
    bool           prof_on = false;
    ubatch_profile prof[2];

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // the context passed as llama_context_params::ctx_other, e.g. the target of a draft context, it must outlive this context
    llama_context * ctx_parent = nullptr;

    // the scheduler is a child of the scheduler of ctx_parent and allocates its graphs in the compute buffers of the parent
    bool sched_child = false;

    // the contexts whose scheduler is a child of the scheduler of this context
    std::vector<llama_context *> ctx_children;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // the last result of resolve_act_type(), it is logged again only when it changes
    std::string act_type_msg;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_nextn, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
