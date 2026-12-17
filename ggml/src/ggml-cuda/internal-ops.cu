#include "internal-ops.cuh"
#include "ggml-cuda.h"

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(const ggml_tensor * op) {
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// MoE cache lookup (see ggml_cuda_moe_lookup_params): src[0] ids I32 [n_used*n_tokens], src[1] slot map I32 [n_expert],
// src[2] log I32 [GGML_CUDA_MOE_LOOKUP_LOG], src[3] router weights F32 like the ids if tail_ratio > 0; dst slots I32 [n_used, n_tokens]
// a hit reads its cached slot, a miss is copied into a staging slot, a tail miss (see moe_cache_lru::plan) reads a zero slot
// of its rank, unique within its token; the slot map is not changed: the host replays the log and updates it between graphs
// every block repeats the lookup, block 0 writes the slots and the log; all blocks copy the staged misses together:
// the copy reads pinned host memory over PCIe, so it needs the whole GPU and several loads in flight per thread to hide the latency
#define CUDA_MOE_LOOKUP_BLOCK_SIZE 256
#define CUDA_MOE_LOOKUP_UNROLL     4

static __global__ void moe_cache_lookup(const int32_t * __restrict__ ids, const float * __restrict__ w, const int32_t * __restrict__ map,
        int32_t * __restrict__ log, int32_t * __restrict__ slots, const ggml_cuda_moe_lookup_params p, const int n_ids, const int n_used) {
    __shared__ int32_t s_ids[GGML_CUDA_MOE_LOOKUP_MAX_IDS];
    __shared__ float   s_wmax[GGML_CUDA_MOE_LOOKUP_MAX_IDS];
    __shared__ int32_t s_stage[GGML_CUDA_MOE_LOOKUP_MAX_IDS]; // 1 if the entry is the first one of a staged miss
    __shared__ int32_t s_rank[GGML_CUDA_MOE_LOOKUP_MAX_IDS];  // staging index of that miss
    __shared__ int32_t s_miss[GGML_CUDA_MOE_LOOKUP_MAX_IDS];  // expert of each staged miss
    __shared__ int32_t s_n_miss;

    const int t        = threadIdx.x;
    const int n_tokens = n_ids / n_used;

    if (t < n_ids) {
        s_ids[t] = ids[t];
    }
    if (t < n_tokens && w != nullptr) {
        float m = 0.0f;
        for (int k = 0; k < n_used; ++k) {
            m = fmaxf(m, w[t*n_used + k]);
        }
        s_wmax[t] = m;
    }
    __syncthreads();

    int  e     = -1;
    int  s     = -1;
    int  first = -1;
    bool miss  = false;
    if (t < n_ids) {
        e     = s_ids[t];
        s     = map[e];
        miss  = s < 0 || s >= p.n_slots;
        first = t;
        for (int k = 0; k < t; ++k) {
            if (s_ids[k] == e) {
                first = k;
                break;
            }
        }
        bool skip = false;
        if (miss && first == t) {
            // a tail miss: every token selects it at rank tail_rank or later (and below the weight share)
            skip = p.tail_rank > 0 && p.tail_rank < n_used && p.n_zero >= n_used;
            for (int k = t; k < n_ids && skip; ++k) {
                if (s_ids[k] == e) {
                    skip = k % n_used >= p.tail_rank && (w == nullptr || w[k] < p.tail_ratio*s_wmax[k / n_used]);
                }
            }
        }
        s_stage[t] = miss && first == t && !skip;
    }
    __syncthreads();

    if (t < n_ids && s_stage[t]) {
        int k = 0;
        for (int i = 0; i < t; ++i) {
            k += s_stage[i];
        }
        s_rank[t] = k;
        s_miss[k] = e;
    }
    if (t == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            n += s_stage[i];
        }
        s_n_miss = n;
    }
    __syncthreads();

    if (blockIdx.x == 0 && t < n_ids) {
        int slot = s;
        if (miss) {
            slot = s_stage[first] ? p.n_slots + p.n_zero + s_rank[first] : p.n_slots + t % n_used;
        }
        slots[t] = slot;
        log[1 + t] = e;
        log[1 + GGML_CUDA_MOE_LOOKUP_MAX_IDS + t] = w != nullptr ? __float_as_int(w[t]) : 0;
        if (t == 0) {
            log[0] = n_ids;
        }
    }

    const int n_miss = s_n_miss;
    if (n_miss == 0) {
        return;
    }
    const size_t stride = (size_t) gridDim.x*blockDim.x;
    for (int ip = 0; ip < p.n_tensors; ++ip) {
        if (p.expert_size[ip] % 16 != 0) {
            // per-expert scales: a few floats per miss
            const size_t n4    = p.expert_size[ip] / 4;
            const size_t total = n4*n_miss;
            const float * src  = (const float *) p.src[ip];
            float       * dst  = (float *) p.dst[ip] + (size_t) (p.n_slots + p.n_zero)*n4;
            for (size_t i = (size_t) blockIdx.x*blockDim.x + t; i < total; i += stride) {
                const size_t k = i / n4;
                dst[i] = src[(size_t) s_miss[k]*n4 + (i - k*n4)];
            }
            continue;
        }
        // the staged misses of a tensor as one flat range of int4: miss k, element j is at k*n16 + j
        const size_t n16   = p.expert_size[ip] / 16;
        const size_t total = n16*n_miss;
        const char * src   = (const char *) p.src[ip];
        char       * dst   = (char *) p.dst[ip] + (size_t) (p.n_slots + p.n_zero)*p.expert_size[ip];
        for (size_t i0 = (size_t) blockIdx.x*blockDim.x + t; i0 < total; i0 += stride*CUDA_MOE_LOOKUP_UNROLL) {
            int4 v[CUDA_MOE_LOOKUP_UNROLL];
#pragma unroll
            for (int u = 0; u < CUDA_MOE_LOOKUP_UNROLL; ++u) {
                const size_t i = i0 + u*stride;
                if (i < total) {
                    const size_t k = i / n16;
                    v[u] = ((const int4 *) (src + (size_t) s_miss[k]*p.expert_size[ip]))[i - k*n16];
                }
            }
#pragma unroll
            for (int u = 0; u < CUDA_MOE_LOOKUP_UNROLL; ++u) {
                const size_t i = i0 + u*stride;
                if (i < total) {
                    ((int4 *) dst)[i] = v[u];
                }
            }
        }
    }
}

static const ggml_cuda_moe_lookup_params * ggml_cuda_moe_lookup_get_params(const ggml_tensor * op) {
    const ggml_cuda_moe_lookup_params * p;
    memcpy(&p, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(p));
    return p;
}

static bool ggml_cuda_moe_lookup_supported(const ggml_tensor * op) {
    const ggml_tensor * ids = op->src[0];
    const ggml_tensor * map = op->src[1];
    const ggml_tensor * log = op->src[2];
    const ggml_tensor * w   = op->src[3];
    const ggml_cuda_moe_lookup_params * p = ggml_cuda_moe_lookup_get_params(op);
    if (p == nullptr || ids == nullptr || map == nullptr || log == nullptr) {
        return false;
    }
    if (ids->type != GGML_TYPE_I32 || map->type != GGML_TYPE_I32 || log->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 ||
            !ggml_is_contiguous(ids) || !ggml_is_contiguous(map) || !ggml_is_contiguous(log) || !ggml_is_contiguous(op) ||
            ggml_nelements(ids) != ggml_nelements(op) || ggml_nelements(ids) > GGML_CUDA_MOE_LOOKUP_MAX_IDS ||
            ggml_nelements(log) < GGML_CUDA_MOE_LOOKUP_LOG || op->ne[0] <= 0 || ggml_nelements(op) % op->ne[0] != 0) {
        return false;
    }
    if ((p->tail_ratio > 0.0f) != (w != nullptr) || (w != nullptr && (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || ggml_nelements(w) != ggml_nelements(ids)))) {
        return false;
    }
    if (p->n_stage <= 0 || p->n_stage > 65535 || p->n_tensors <= 0 || p->n_tensors > GGML_CUDA_MOE_LOOKUP_MAX_TENSORS) {
        return false;
    }
    for (int ip = 0; ip < p->n_tensors; ++ip) {
        const size_t align = p->expert_size[ip] % 16 == 0 ? 16 : 4;
        if (p->expert_size[ip] == 0 || p->expert_size[ip] % 4 != 0 || (uintptr_t) p->src[ip] % align != 0 || (uintptr_t) p->dst[ip] % align != 0) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_moe_lookup(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_moe_lookup_params * p = ggml_cuda_moe_lookup_get_params(dst);
    const ggml_tensor * w = dst->src[3];

    const int grid = 2*ggml_cuda_info().devices[ctx.device].nsm;
    moe_cache_lookup<<<grid, CUDA_MOE_LOOKUP_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const int32_t *) dst->src[0]->data, w != nullptr ? (const float *) w->data : nullptr, (const int32_t *) dst->src[1]->data,
        (int32_t *) dst->src[2]->data, (int32_t *) dst->data, *p, (int) ggml_nelements(dst), (int) dst->ne[0]);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",    ggml_cuda_internal_saxpy_supported, ggml_cuda_internal_saxpy },
    { "llama_moe_cache_lookup", ggml_cuda_moe_lookup_supported,     ggml_cuda_moe_lookup     },
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
