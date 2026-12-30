#include "llama-moe-cache-dyn.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-elastic.h"

#include "ggml-cpp.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t n_cap    = 0; // slots in use: an elastic cache leaves [n_cap, n_slots) out of the lists, empty
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token
    std::vector<float>    token_wmax; // [n_tokens] top router weight of each token

    // LFU with decay: use counts of every expert, halved after lfu_window lookups so that they follow the recent routing
    // (the routing of a MoE model changes within a few tokens, a long-term profile predicts it poorly)
    // once the cache is full, a miss is uploaded only if it beats the least used expert not selected now by lfu_margin,
    // the other misses are computed on the CPU
    static constexpr int32_t lfu_window_slots = 10; // decay period in lookups per slot, ~10 tokens for 1/50 of the experts
    static constexpr int32_t lfu_margin       = 2;  // count lead an upload needs: an upload costs ~2x a CPU computation
    bool lfu = false;
    std::vector<uint16_t> cnt; // [n_layer*n_expert]
    uint32_t lfu_window = 0;
    uint32_t lfu_n_inc  = 0;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots, int32_t n_cap, bool lfu) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        GGML_ASSERT(n_cap > 0 && n_cap <= n_slots);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->n_cap    = n_cap;
        this->empty    = n_slots;
        this->lfu      = lfu;
        if (lfu) {
            cnt.assign((size_t) n_layer*n_expert, 0);
            lfu_window = (uint32_t) n_cap*lfu_window_slots;
            lfu_n_inc  = 0;
        }
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        // init() also empties a used cache (e.g. after its memory was lent to a layer-major prefill):
        // a stale count would keep it "full" with every slot empty
        n_filled = 0;
        prev.assign(n_slots, -1);
        next.assign(n_slots, -1);
        for (int32_t s = 0; s < n_cap; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_cap ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_cap - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        if (list_of[s] == c && s == tail[c]) {
            return;
        }
        unlink(s);

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // takes slot s out of its list
    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
        prev[s] = -1;
        next[s] = -1;
    }

    // changes the number of slots in use: a shrink evicts the experts of the slots [n, n_cap),
    // a growth adds empty slots that the next misses take first
    void set_cap(int32_t n) {
        GGML_ASSERT(n > 0 && n <= n_slots);
        if (n < n_cap) {
            for (int32_t s = n; s < n_cap; ++s) {
                unlink(s);
                if (key_of[s] >= 0) {
                    slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
                    key_of[s] = -1;
                    n_filled--;
                }
                list_of[s] = 0;
            }
        } else {
            // the least recently used end of list 0, so victim() returns them before evicting
            for (int32_t s = n_cap; s < n; ++s) {
                key_of[s]  = -1;
                list_of[s] = 0;
                prev[s]    = -1;
                next[s]    = head[0];
                if (head[0] >= 0) {
                    prev[head[0]] = s;
                } else {
                    tail[0] = s;
                }
                head[0] = s;
            }
        }
        n_cap = n;
        if (lfu) {
            lfu_window = (uint32_t) n_cap*lfu_window_slots;
        }
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    // the least used expert of a full cache that is not selected in layer il now, -1 if every slot is
    int32_t victim_lfu(int32_t il) const {
        int32_t  res = -1;
        uint32_t min = UINT32_MAX;
        for (int32_t s = 0; s < n_cap; ++s) {
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            if (is_selected(il, key)) {
                continue;
            }
            if (cnt[key] < min) {
                min = cnt[key];
                res = s;
                if (min == 0) {
                    break;
                }
            }
        }
        return res;
    }

    // counts the experts selected by one token in layer il like a lookup of that token, for a routing computed without plan()
    void lfu_count_token(int32_t il, const int32_t * ids, int32_t n_used) {
        uniq.clear();
        for (int32_t i = 0; i < n_used; ++i) {
            if (ids[i] >= 0 && ids[i] < n_expert) {
                uniq.push_back(ids[i]);
            }
        }
        lfu_count(il);
    }

    void lfu_count(int32_t il) {
        for (int32_t e : uniq) {
            uint16_t & c = cnt[make_key(il, e)];
            c += c < UINT16_MAX;
        }
        lfu_n_inc += uniq.size();
        if (lfu_n_inc >= lfu_window) {
            lfu_n_inc = 0;
            for (uint16_t & c : cnt) {
                c >>= 1;
            }
        }
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // with tail_rank > 0, a miss that every token selects at rank tail_rank or later (ids are sorted by rank) also reads a
    // zero slot but is neither uploaded nor computed: it contributes zero, the other experts keep their weights
    // with w (router weights in the layout of ids), such a miss is skipped only if every token weighs it below tail_ratio times
    // the token's top weight
    // with lfu and has_cpu, n_cpu is not used: once the cache is full, the misses that do not win a slot go to the CPU
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, bool has_cpu, F && n_cpu,
            int32_t tail_rank, const float * w, float tail_ratio, std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit, size_t & n_skip) {
        fills.clear();
        cpu.clear();
        n_hit  = 0;
        n_skip = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_cap) {
            return false;
        }

        int32_t * slots = slot_map[il];
        if (lfu) {
            lfu_count(il);
        }

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
        token_zero.assign(n_tokens, 0);

        // gives expert e a zero slot not used yet by any of its tokens, returns the slot or -1
        auto take_zero = [&](int32_t e) -> int32_t {
            uint64_t used = 0;
            for (int64_t it = 0; it < n_tokens; ++it) {
                for (int32_t k = 0; k < n_used; ++k) {
                    if (ids[it*n_used + k] == e) {
                        used |= token_zero[it];
                    }
                }
            }
            int32_t z = 0;
            while (z < 64 && (used >> z & 1)) {
                z++;
            }
            if (z >= n_zero) {
                return -1;
            }
            for (int64_t it = 0; it < n_tokens; ++it) {
                for (int32_t k = 0; k < n_used; ++k) {
                    if (ids[it*n_used + k] == e) {
                        token_zero[it] |= 1ull << z;
                    }
                }
            }
            slots[e] = n_slots + z;
            return n_slots + z;
        };

        // puts expert e into slot s, evicting its expert
        auto put = [&](int32_t e, int32_t s) {
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        };

        if (tail_rank > 0 && tail_rank < n_used && n_zero > 0) {
            if (w != nullptr) {
                token_wmax.assign(n_tokens, 0.0f);
                for (size_t j = 0; j < n_ids; ++j) {
                    token_wmax[j / n_used] = std::max(token_wmax[j / n_used], w[j]);
                }
            }
            size_t n_keep = misses.size();
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                bool tail = true;
                for (size_t j = 0; j < n_ids && tail; ++j) {
                    tail = ids[j] != e || ((int32_t) (j % n_used) >= tail_rank && (w == nullptr || w[j] < tail_ratio * token_wmax[j / n_used]));
                }
                if (tail && take_zero(e) >= 0) {
                    n_skip++;
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                i++;
            }
            misses.resize(n_keep);
        }

        if (lfu && has_cpu && n_zero > 0 && n_filled == n_cap) {
            // the most used misses take the slots of less used experts, the others are computed on the CPU
            const uint16_t * c = cnt.data() + make_key(il, 0);
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) { return c[a] != c[b] ? c[a] > c[b] : a < b; });
            size_t i = 0;
            for (; i < misses.size(); ++i) {
                const int32_t s = victim_lfu(il);
                if (s < 0 || (key_of[s] >= 0 && c[misses[i]] <= cnt[key_of[s]] + lfu_margin)) {
                    break; // the misses are sorted, the rest lose too
                }
                put(misses[i], s);
            }
            for (; i < misses.size(); ++i) {
                const int32_t e = misses[i];
                const int32_t s = take_zero(e);
                if (s >= 0) {
                    cpu.push_back({ e, s });
                    continue;
                }
                // no zero slot left for one of its tokens: upload it anyway
                const int32_t v = victim_lfu(il);
                put(e, v >= 0 ? v : victim(il));
            }
            clock[il] += n_tokens;
            return true;
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                const int32_t s = take_zero(e);
                if (s < 0) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                cpu.push_back({ e, s });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            put(e, victim(il));
        }
        clock[il] += n_tokens;
        return true;
    }
};

using llama_moe_cache_scales = std::array<ggml_tensor *, LLAMA_MOE_CACHE_SCALE_COUNT>;

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer, const llama_weight_scales * ws = nullptr, std::vector<llama_moe_cache_scales> * scales = nullptr) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
            if (scales != nullptr) {
                scales->push_back({ ws->get(t), ws->get_input(t) });
            }
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache_dyn::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;   // elastic: the mapped bytes
        size_t fixed_size = 0; // elastic: the head of the buffer that stays mapped (scales, maps, logs), granule aligned

        // device lookup: the slot maps of all layers, I32 [n_expert, n_layer], and the lookup logs, I32 [GGML_CUDA_MOE_LOOKUP_LOG, n_layer]
        ggml_tensor * dmap = nullptr;
        ggml_tensor * dlog = nullptr;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows;
        std::vector<llama_moe_cache_scales> scale_banks;
        size_t n_scalar = 0; // per-tensor scales of all layers
        size_t host_bytes = 0;
        int32_t n_slots = 0; // slots of the banks; elastic: of the reserved banks, the slot indices of the zero and staging slots
        int32_t n_cap = 0;   // slots in use: n_slots, or for an elastic cache the mapped ones
        int32_t n_min = 0;   // the floor of n_cap: the graphs read the cache for ubatches whose experts fit into it
        size_t slot_bytes = 0;         // the bytes of one slot in the expert banks
        std::vector<size_t> bank_offs; // elastic: offset of each expert bank in the device buffer, granule aligned
        moe_cache_lru lru;
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        int32_t n_used = 0;                 // experts selected per token by the graph, set by build_lookup
        const ggml_tensor * weights        = nullptr; // router weights of the last graph built, read for the tail ratio
        const ggml_tensor * weights_lookup = nullptr; // the slot lookup of that graph, the weights are valid only for it
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        std::vector<const uint8_t *> pinned; // device lookup: the experts in pinned host memory, in the order of the banks
        int32_t dev_variant = 0;            // device lookup params of the last graph built: 0 with the tail skip, 1 without
        std::vector<std::array<std::vector<float>, LLAMA_MOE_CACHE_SCALE_COUNT>> scales;
        std::vector<std::array<size_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_pin; // device lookup: offsets of the per-expert scales in scale_pin_host, SIZE_MAX if none
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
        llama_moe_cache_scales scales;
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t skip   = 0; // tail misses skipped
        size_t bytes  = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches
    stats stats_dev;   // device lookups (ubatch <= max_dev_tokens), as replayed on the host; cpu = misses staged and not cached
    size_t dev_staged_bytes = 0;

    // device lookup (--moe-cache-device-lookup): the experts are pinned in host memory, a kernel looks up the slots and copies
    // the misses into staging slots after the cached and zero slots, the host replays its log with plan() before the next graph
    // and uploads the experts plan() caches from the pinned memory, so a miss is cached one graph later
    static constexpr int64_t max_dev_tokens = 8;
    struct pinned_span {
        const char * lo;   // range of the host experts, page aligned
        const char * hi;
        char       * host; // pinned address of lo: a copy-on-write view of the model file, or lo
        char       * dev;  // device address of lo
        bool copy_view;
    };
    const llama_model * model_ref = nullptr;
    void (*unregister_mapped)(void *) = nullptr;
    std::vector<pinned_span> pinned_spans;
    std::vector<std::pair<ggml_tensor *, void *>> rebound; // expert tensors pointed at their pinned copy, with the original data
    std::vector<float> scale_pin_buf;     // the per-expert scales of the cached layers, read by the device lookup for the staged misses
    float * scale_pin_host = nullptr;     // page aligned start in scale_pin_buf, pinned
    char  * scale_pin_dev  = nullptr;     // its device address
    bool    dev_lookup = false;
    int32_t n_stage    = 0; // staging slots per group
    int32_t dmap_stride = 0;
    std::vector<ggml_cuda_moe_lookup_params> lookup_params; // [2*n_layer] with and without the tail skip
    std::vector<int32_t> dmap_host; // [n_device][n_layer][dmap_stride]
    std::vector<int32_t> dlog_host; // [n_device][n_layer][GGML_CUDA_MOE_LOOKUP_LOG]
    bool pending = false;           // a graph may have run device lookups since the last prepare()
    bool replay_due = false;        // dlog_host holds the logs of the previous graph, replayed by launched()
    std::vector<int32_t> dlog_zero; // [n_layer][GGML_CUDA_MOE_LOOKUP_LOG] zeros

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;

    float    cpu_share = 0.0f;
    int32_t  tail_rank = 0;   // misses selected only at this rank or later are skipped, 0 = off
    float    tail_ratio = 0.0f; // > 0: of those, only the misses below this share of each token's top router weight are skipped
    std::vector<float> wts;   // router weights of the last slot lookup, read with ids when tail_ratio > 0
    bool     lfu       = false; // LFU replacement instead of ClassLRU
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // host time of the copy callback for small ubatches, LLAMA_MOE_CACHE_TIMING=1 (profiling)
    struct timing {
        int64_t pre = 0, sync = 0, plan = 0, upload = 0, tail = 0;
        size_t  calls = 0;
    } tm;
    const bool timing_on = getenv("LLAMA_MOE_CACHE_TIMING") != nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    // per-tensor scales: device copy, model tensor
    std::vector<std::pair<ggml_tensor *, const ggml_tensor *>> scalar_scales;

    // elastic cache (--moe-cache-elastic): CUDA VMM buffers, the slots of each expert bank in [n_cap + 1, n_slots) are not mapped
    bool    elastic  = false;
    size_t  vmm_gran = 0;
    bool  (*vmm_map)  (ggml_backend_buffer_t, size_t, size_t) = nullptr;
    void  (*vmm_unmap)(ggml_backend_buffer_t, size_t, size_t) = nullptr;
    size_t (*vmm_mapped)(ggml_backend_buffer_t) = nullptr;
    size_t  margin   = (size_t) 512 << 20; // free device memory kept by the cache, LLAMA_MOE_CACHE_MARGIN_MIB
    static constexpr size_t  hysteresis = (size_t) 256 << 20; // the cache grows once the free memory exceeds margin + hysteresis
    static constexpr size_t  floor_size = (size_t) 256 << 20; // the cache keeps at least the slots of this size
    static constexpr int64_t tick_us    = 500000; // prepare() checks the free memory at most this often
    int64_t t_tick     = 0;
    std::vector<llama_moe_elastic_governor> governors; // [device]
    std::vector<bool> floor_warned;                    // [device] logged that the floor is above the free memory, until it recovers
    bool    maps_dirty = false; // a shrink emptied slot maps: the device maps are uploaded before the next graph

    // the device memory is lent out (see lend()) until reset()
    bool    lent      = false;
    int32_t lent_dev  = -1;
    size_t  lent_L    = 0;     // the usable size of the lent buffer
    size_t  lent_keep = 0;     // the part of it that the borrower uses, see lent_use()
    size_t  drop_off  = SIZE_MAX; // the banks from this offset of the lent buffer on are unmapped, see drop_tail()
    // the routing of the prefill that borrowed the memory, [layer][token*n_used + k], counted by reset()
    std::vector<std::vector<int32_t>> prefill_ids;
    int32_t prefill_n_used = 0;
    // the cache state when it was lent, restored by reset()
    std::vector<moe_cache_lru> saved_lru;         // [group]
    std::vector<std::vector<int32_t>> saved_maps; // [layer] slot maps, empty for the layers without one

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t tail_rank, float tail_ratio, int32_t policy, bool device_lookup, bool elastic_req) :
            n_expert_used(model.hparams.n_expert_used_max()), model_ref(&model), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            tail_rank(std::max(tail_rank, 0)), tail_ratio(std::clamp(tail_ratio, 0.0f, 1.0f)), lfu(policy == 1) {
        if (lfu && this->cpu_share <= 0.0f) {
            LLAMA_LOG_WARN("%s: the LFU MoE cache policy needs a CPU share > 0, using ClassLRU\n", __func__);
            lfu = false;
        }
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }
        if (elastic_req && !no_alloc) {
            elastic = init_vmm();
            if (!elastic) {
                LLAMA_LOG_WARN("%s: the elastic MoE cache needs CUDA virtual memory management, using a fixed size\n", __func__);
            }
            if (const char * m = getenv("LLAMA_MOE_CACHE_MARGIN_MIB"); m != nullptr && *m != '\0') {
                margin = (size_t) std::max(0L, std::strtol(m, nullptr, 10)) << 20;
            }
            governors.resize(devices.size());
            for (auto & g : governors) {
                g.margin     = margin;
                g.hysteresis = hysteresis;
            }
            floor_warned.assign(devices.size(), false);
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            std::vector<llama_moe_cache_scales> scales;
            auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            std::vector<std::array<int64_t, LLAMA_MOE_CACHE_SCALE_COUNT>> scale_rows(experts.size(), { 0, 0 });
            size_t n_scalar = 0;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    const ggml_tensor * s = scales[ip][k];
                    if (s != nullptr) {
                        GGML_ASSERT(s->type == GGML_TYPE_F32 && ggml_is_contiguous(s));
                        if (ggml_nelements(s) > 1) {
                            GGML_ASSERT((s->ne[0] == experts[ip]->ne[2] && s->ne[1] == 1) ||
                                        (s->ne[0] == experts[ip]->ne[1] && s->ne[1] == experts[ip]->ne[2]));
                            scale_rows[ip][k] = ggml_nelements(s)/experts[ip]->ne[2];
                        } else {
                            n_scalar++;
                        }
                    }
                }
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts) && g.scale_rows == scale_rows; });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->scale_rows = scale_rows;
            }
            it->layers.push_back(il);
            it->n_scalar += n_scalar;
            for (size_t ip = 0; ip < experts.size(); ++ip) {
                const size_t bytes = ggml_nbytes(experts[ip]) + (scale_rows[ip][0] + scale_rows[ip][1])*experts[ip]->ne[2]*sizeof(float);
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // each miss of a token gets its own zero slot: batches of up to max_batch tokens read the slots, and CUDA MUL_MAT_ID
        // does not support an expert repeated within a token for batches above 8 (TAG_MUL_MAT_ID_DUPLICATE_ID in
        // test-backend-ops), so one shared slot would need those batches to upload their misses instead
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;

        // with the device lookup, the staging slots follow the zero slots
        if (device_lookup && !no_alloc) {
            dev_lookup = pin_experts(model);
        }
        n_stage = dev_lookup ? (int32_t) std::min<int64_t>(GGML_CUDA_MOE_LOOKUP_MAX_IDS, max_dev_tokens*n_expert_used) : 0;

        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.ref[ip]->nb[2]*(n_slots + n_zero + n_stage + 1), alignment);
                for (int64_t rows : g.scale_rows[ip]) {
                    if (rows > 0) {
                        res += GGML_PAD(rows*sizeof(float)*(n_slots + n_zero + n_stage + 1), alignment);
                    }
                }
            }
            res += g.n_scalar*GGML_PAD(sizeof(float), alignment);
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        // a group whose share cannot hold the experts of one token is not cached, and its share goes to the other groups:
        // a model with mixed expert types has many small groups (Swift-Qwen3.8 IQ3_XXS: 9), and with a small budget most of
        // them dropped out and left their share unused (256 MiB allocated 70 MiB)
        std::vector<bool> active(groups.size(), true);
        for (bool changed = true; changed; ) {
            changed = false;
            std::vector<size_t> active_bytes(devices.size(), 0);
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (active[ig]) {
                    active_bytes[groups[ig].id] += groups[ig].host_bytes;
                }
            }
            // a device left without cached groups gives its share to the other devices too
            double active_split = 0.0;
            for (size_t id = 0; id < devices.size(); ++id) {
                active_split += active_bytes[id] > 0 ? devices[id].split : 0.0;
            }
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                g.n_slots = 0;
                if (!active[ig]) {
                    continue;
                }
                const device & d = devices[g.id];
                const size_t  budget    = (size_t) ((double) size*d.split/active_split*g.host_bytes/active_bytes[g.id]);
                const int32_t max_slots = g.layers.size()*g.ref[0]->ne[2];
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
                if (g.n_slots < n_expert_used && !elastic) {
                    active[ig] = false;
                    changed    = true;
                }
            }
        }
        for (group & g : groups) {
            g.n_cap = g.n_min = g.n_slots;
            for (const ggml_tensor * t : g.ref) {
                g.slot_bytes += t->nb[2];
            }
        }
        if (elastic) {
            // the banks are reserved for the whole device memory, split like the budget; the slots up to n_cap are mapped
            std::vector<size_t> dev_bytes(devices.size(), 0);
            for (const group & g : groups) {
                dev_bytes[g.id] += g.host_bytes;
            }
            for (group & g : groups) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(ggml_backend_get_device(devices[g.id].backend), &free, &total);
                const double  share     = (double) g.host_bytes/dev_bytes[g.id];
                const int32_t max_slots = g.layers.size()*g.ref[0]->ne[2];
                auto fit = [&](size_t budget) {
                    int32_t n = 0;
                    while (n < max_slots && alloc_size(g, n + 1) <= budget) {
                        n++;
                    }
                    return n;
                };
                const int32_t n_init = g.n_slots;
                g.n_slots = std::max(fit((size_t) (total*share)), n_init);
                // the cache must hold the experts of a ubatch it serves, so the graphs do not depend on its size
                g.n_min   = std::min<int32_t>(g.n_slots, std::max<int32_t>(std::min<int64_t>(max_batch*n_expert_used, g.ref[0]->ne[2]), fit((size_t) (floor_size*share))));
                g.n_cap   = std::clamp(n_init, g.n_min, g.n_slots);
                if (g.n_slots < n_expert_used) {
                    throw std::runtime_error("the device memory is too small for the elastic MoE cache");
                }
            }
            std::fill(active.begin(), active.end(), true);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (!active[ig]) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                continue;
            }
            g.lru.init(model.layers.size(), g.ref[0]->ne[2], g.n_slots, g.n_cap, lfu);
            size_t n_scales = 0;
            for (const auto & rows : g.scale_rows) {
                n_scales += std::count_if(rows.begin(), rows.end(), [](int64_t r) { return r > 0; });
            }
            n_tensors[g.id] += (g.ref.size() + n_scales)*(1 + g.layers.size()) + g.n_scalar;
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (dev_lookup) {
            for (size_t id = 0; id < devices.size(); ++id) {
                n_tensors[id] += n_tensors[id] > 0 ? 2 : 0;
            }
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                const ggml_tensor * t = g.ref[ip];
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + n_stage + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                llama_moe_cache_scales scale_banks = {};
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (g.scale_rows[ip][k] > 0) {
                        scale_banks[k] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, g.scale_rows[ip][k], g.n_slots + n_zero + n_stage + 1);
                        ggml_format_name(scale_banks[k], "moe_cache.%zu.%s.%s", ig, t->name, k == LLAMA_MOE_CACHE_SCALE_WEIGHT ? "scale" : "input_scale");
                    }
                }
                g.scale_banks.push_back(scale_banks);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                std::vector<llama_moe_cache_scales> scales;
                l.experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                l.scales.resize(l.experts.size());
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero + n_stage, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    llama_moe_cache_scales bound = scales[ip];
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        ggml_tensor * scale      = scales[ip][k];
                        ggml_tensor * scale_bank = g.scale_banks[ip][k];
                        if (scale_bank == nullptr) {
                            if (scale != nullptr) {
                                bound[k] = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
                                ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                                scalar_scales.emplace_back(bound[k], scale);
                            }
                            continue;
                        }
                        if (!no_alloc) {
                            l.scales[ip][k].resize(ggml_nelements(scale));
                            ggml_backend_tensor_get(scale, l.scales[ip][k].data(), 0, ggml_nbytes(scale));
                        }
                        const int64_t rows = g.scale_rows[ip][k];
                        // like the cached experts, the view covers the staging slots
                        bound[k] = rows == 1 ? ggml_view_1d(ctx, scale_bank, g.n_slots + n_zero + n_stage, 0) :
                            ggml_view_2d(ctx, scale_bank, rows, g.n_slots + n_zero + n_stage, scale_bank->nb[1], 0);
                        ggml_format_name(bound[k], "moe_cache.%s", scale->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached, bound };
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_cap);
        }

        if (dev_lookup) {
            for (const group & g : groups) {
                dmap_stride = std::max<int32_t>(dmap_stride, g.ref[0]->ne[2]);
            }
            for (device & d : devices) {
                if (!d.ctx) {
                    continue;
                }
                d.dmap = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, dmap_stride, layers.size());
                d.dlog = ggml_new_tensor_2d(d.ctx.get(), GGML_TYPE_I32, GGML_CUDA_MOE_LOOKUP_LOG, layers.size());
                ggml_set_name(d.dmap, "moe_cache.dev_slot_maps");
                ggml_set_name(d.dlog, "moe_cache.dev_lookup_logs");
            }
            dmap_host.assign(devices.size()*layers.size()*dmap_stride, -1);
            dlog_host.assign(devices.size()*layers.size()*GGML_CUDA_MOE_LOOKUP_LOG, 0);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            if (elastic) {
                if (!alloc_elastic(d)) {
                    throw std::runtime_error("failed to allocate the elastic MoE cache");
                }
            } else {
                d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            }
            if (!no_alloc && !elastic) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            init_contents();

            if (dev_lookup) {
                init_lookup_params();
                rebind_experts();
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            if (lfu) {
                LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, LFU, misses that lose to the cached experts on the CPU\n", __func__,
                    ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0);
            } else {
                LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                    ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            }
            if (dev_lookup) {
                LLAMA_LOG_INFO("%s: device lookup for ubatches of up to %d tokens, %d staging slots per group\n", __func__, (int) max_dev_tokens, n_stage);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_cap, 100.0*g.n_cap/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_cap/(g.layers.size()*n_expert_used));
                    if (elastic) {
                        LLAMA_LOG_INFO("%s: elastic: %d to %d slots, %.0f MiB of free device memory kept\n", __func__, g.n_min, g.n_slots, margin/1024.0/1024.0);
                    }
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // the CUDA VMM functions for the elastic cache, false if a device does not provide them
    bool init_vmm() {
        for (const device & d : devices) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
            ggml_backend_reg_t reg = dev != nullptr ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg == nullptr) {
                return false;
            }
            auto fn_gran = (size_t (*)(ggml_backend_buffer_type_t))       ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_granularity");
            vmm_map      = (bool (*)(ggml_backend_buffer_t, size_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_map");
            vmm_unmap    = (void (*)(ggml_backend_buffer_t, size_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_unmap");
            vmm_mapped   = (size_t (*)(ggml_backend_buffer_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_mapped");
            if (!fn_gran || !vmm_map || !vmm_unmap || !vmm_mapped || ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_vmm_buffer_alloc") == nullptr) {
                return false;
            }
            const size_t gran = fn_gran(d.buft);
            if (gran == 0) {
                return false;
            }
            vmm_gran = std::max(vmm_gran, gran);
        }
        return !devices.empty();
    }

    // the bytes of the reserved region of expert bank ip of group g
    size_t bank_region(const group & g, size_t ip) const {
        return GGML_PAD(ggml_backend_buft_get_alloc_size(devices[g.id].buft, g.banks[ip]), vmm_gran);
    }

    // reserves the device buffer of an elastic cache: the scales, slot maps and logs in a mapped head, then each expert bank
    // in its own granules, mapped as sync_mapping() says
    bool alloc_elastic(device & d) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(d.buft);
        auto fn_alloc = (ggml_backend_buffer_t (*)(ggml_backend_buffer_type_t, size_t))
            ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_vmm_buffer_alloc");
        const int32_t id = (int32_t) (&d - devices.data());

        std::unordered_set<const ggml_tensor *> banks;
        for (const group & g : groups) {
            if (g.id == id) {
                banks.insert(g.banks.begin(), g.banks.end());
            }
        }
        const size_t alignment = ggml_backend_buft_get_alignment(d.buft);
        std::vector<std::pair<ggml_tensor *, size_t>> fixed;
        size_t off = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src == nullptr && banks.count(t) == 0) {
                fixed.emplace_back(t, off);
                off += GGML_PAD(ggml_backend_buft_get_alloc_size(d.buft, t), alignment);
            }
        }
        d.fixed_size = GGML_PAD(std::max<size_t>(off, 1), vmm_gran);
        size_t total = d.fixed_size;
        for (group & g : groups) {
            if (g.id != id || g.n_slots == 0) {
                continue;
            }
            g.bank_offs.clear();
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                g.bank_offs.push_back(total);
                total += bank_region(g, ip);
            }
        }

        ggml_backend_buffer_t buf = fn_alloc(d.buft, total);
        if (buf == nullptr) {
            return false;
        }
        d.buf.reset(buf);
        // map before the tensors are initialized: a quantized tensor gets its padding cleared
        if (!sync_mapping(id)) {
            LLAMA_LOG_ERROR("%s: failed to map %.2f MiB of the elastic MoE cache\n", __func__, d.buf_size/1024.0/1024.0);
            return false;
        }
        char * base = (char *) ggml_backend_buffer_get_base(buf);
        for (const auto & [t, o] : fixed) {
            if (ggml_backend_tensor_alloc(buf, t, base + o) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        for (const group & g : groups) {
            if (g.id != id) {
                continue;
            }
            for (size_t ip = 0; ip < g.bank_offs.size(); ++ip) {
                if (ggml_backend_tensor_alloc(buf, g.banks[ip], base + g.bank_offs[ip]) != GGML_STATUS_SUCCESS) {
                    return false;
                }
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t != nullptr; t = ggml_get_next_tensor(d.ctx.get(), t)) {
            if (t->view_src != nullptr && t->buffer == nullptr && ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                return false;
            }
        }
        ggml_backend_buffer_clear(buf, 0); // clears the mapped parts
        return true;
    }

    // maps the head, the slots [0, n_cap + 1) of each expert bank (MMQ reads past the last expert) and its zero and
    // staging slots, and unmaps the granules between them; false if the memory cannot be mapped, the mapping is then
    // partial and sync_mapping() must be called again with smaller capacities
    // the memory in use by a borrower stays mapped
    bool sync_mapping(int32_t id) {
        GGML_ASSERT(!lent || id != lent_dev || drop_off == SIZE_MAX); // it would map the dropped banks again
        device & d = devices[id];
        const size_t keep = lent && id == lent_dev ? GGML_PAD(lent_keep, vmm_gran) : 0;
        ggml_backend_buffer_t buf = d.buf.get();
        bool ok = vmm_map(buf, 0, d.fixed_size);
        size_t mapped = d.fixed_size;
        for (const group & g : groups) {
            if (g.id != id || g.n_slots == 0) {
                continue;
            }
            for (size_t ip = 0; ip < g.bank_offs.size(); ++ip) {
                const size_t off    = g.bank_offs[ip];
                const size_t region = bank_region(g, ip);
                const size_t stride = g.ref[ip]->nb[2];
                const size_t head   = std::min(region, (size_t) (g.n_cap + 1)*stride);
                const size_t tail   = (size_t) g.n_slots*stride;
                const size_t u0     = std::max(GGML_PAD(head, vmm_gran), keep > off ? keep - off : 0);
                const size_t u1     = tail/vmm_gran*vmm_gran;
                if (u1 > u0) {
                    vmm_unmap(buf, off + u0, u1 - u0);
                }
                ok = ok && vmm_map(buf, off, head);
                ok = ok && vmm_map(buf, off + tail, region - tail);
                mapped += region - (u1 > u0 ? u1 - u0 : 0);
            }
        }
        d.buf_size = mapped;
        return ok;
    }

    // the contiguous mapped bytes from the start of the buffer of device id
    size_t mapped_prefix(int32_t id) const {
        const device & d = devices[id];
        if (!elastic) {
            return ggml_backend_buffer_get_size(d.buf.get());
        }
        size_t p = d.fixed_size;
        for (const group & g : groups) {
            if (g.id != id || g.n_slots == 0) {
                continue;
            }
            for (size_t ip = 0; ip < g.bank_offs.size(); ++ip) {
                const size_t off    = g.bank_offs[ip];
                const size_t region = bank_region(g, ip);
                const size_t stride = g.ref[ip]->nb[2];
                const size_t u0     = GGML_PAD(std::min(region, (size_t) (g.n_cap + 1)*stride), vmm_gran);
                const size_t u1     = (size_t) g.n_slots*stride/vmm_gran*vmm_gran;
                if (off != p) {
                    return p;
                }
                if (u1 > u0) {
                    return off + u0;
                }
                p = off + region;
            }
        }
        return p;
    }

    // the unmapped bytes in the first size bytes of the buffer of device id
    size_t unmapped_before(int32_t id, size_t size) const {
        size_t res = 0;
        for (const group & g : groups) {
            if (g.id != id || g.n_slots == 0) {
                continue;
            }
            for (size_t ip = 0; ip < g.bank_offs.size(); ++ip) {
                const size_t off    = g.bank_offs[ip];
                const size_t stride = g.ref[ip]->nb[2];
                const size_t u0     = off + GGML_PAD(std::min(bank_region(g, ip), (size_t) (g.n_cap + 1)*stride), vmm_gran);
                const size_t u1     = std::min(off + (size_t) g.n_slots*stride/vmm_gran*vmm_gran, GGML_PAD(size, vmm_gran));
                res += u1 > u0 ? u1 - u0 : 0;
            }
        }
        return res;
    }

    // sets the capacity of the groups of device id to n_cap[group], shrinking first; a growth that cannot be mapped is undone
    // returns false if the mapping fails even then
    bool set_capacities(int32_t id, const std::vector<int32_t> & n_cap) {
        const size_t before = devices[id].buf_size;
        bool shrunk = false;
        bool grown  = false;
        std::vector<int32_t> old(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            old[ig] = g.n_cap;
            if (g.id != id || g.n_slots == 0) {
                continue;
            }
            const int32_t n = std::clamp(n_cap[ig], g.n_min, g.n_slots);
            if (n < g.n_cap) {
                g.lru.set_cap(n); // evicts before the slots are unmapped
                if (lent) {
                    // g.lru is empty: evict from the state that reset() restores
                    saved_lru[ig].set_cap(n);
                    for (int32_t il : g.layers) {
                        for (int32_t & s : saved_maps[il]) {
                            if (s >= n && s < g.n_slots) {
                                s = g.lru.empty;
                            }
                        }
                    }
                }
                g.n_cap = n;
                shrunk  = true;
            } else if (n > g.n_cap) {
                g.n_cap = n;
                grown   = true;
            }
        }
        if (!shrunk && !grown) {
            return true;
        }
        if (shrunk && !lent) {
            maps_dirty = true; // reset() uploads the maps of a lent cache, their memory is in use by the borrower
        }
        bool ok = sync_mapping(id);
        if (!ok && grown) {
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                if (groups[ig].id == id && groups[ig].n_cap > old[ig]) {
                    groups[ig].n_cap = old[ig];
                }
            }
            ok = sync_mapping(id);
            LLAMA_LOG_WARN("%s: failed to grow the elastic MoE cache\n", __func__);
        }
        for (group & g : groups) {
            if (g.id == id && g.n_slots > 0 && g.n_cap > g.lru.n_cap) {
                g.lru.set_cap(g.n_cap);
            }
        }
        if (devices[id].buf_size != before) {
            LLAMA_LOG_INFO("%s: elastic MoE cache %.2f -> %.2f MiB mapped\n", __func__, before/1024.0/1024.0, devices[id].buf_size/1024.0/1024.0);
        }
        return ok;
    }

    // resizes the groups of device id so that their expert slots take at most `bytes` (but at least their floors), split like the budget
    bool resize_device(int32_t id, int64_t bytes, bool shrink_only) {
        std::vector<size_t> igs;
        std::vector<llama_moe_elastic_group> parts;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.id == id && g.n_slots > 0) {
                igs.push_back(ig);
                parts.push_back({ (double) g.host_bytes, g.slot_bytes, g.n_min, shrink_only ? g.n_cap : g.n_slots });
            }
        }
        if (parts.empty()) {
            return true;
        }
        const std::vector<int32_t> n = llama_moe_elastic_split(parts, bytes);
        std::vector<int32_t> n_cap(groups.size(), 0);
        for (size_t i = 0; i < igs.size(); ++i) {
            n_cap[igs[i]] = n[i];
        }
        return set_capacities(id, n_cap);
    }

    // the bytes of the expert slots in use on device id
    int64_t slot_bytes_in_use(int32_t id) const {
        int64_t res = 0;
        for (const group & g : groups) {
            if (g.id == id && g.n_slots > 0) {
                res += (int64_t) g.n_cap*g.slot_bytes;
            }
        }
        return res;
    }

    // the mapping of device id after a lend: shrinks to the floor if the capacities cannot be mapped
    void fit_mapping(int32_t id) {
        if (sync_mapping(id)) {
            return;
        }
        LLAMA_LOG_WARN("%s: not enough device memory for the elastic MoE cache, shrinking it to its floor\n", __func__);
        if (!resize_device(id, 0, true) && !sync_mapping(id)) {
            GGML_ABORT("not enough device memory for the floor of the elastic MoE cache");
        }
    }

    // keeps `margin` bytes of device memory free: shrinks the cache below margin/2, grows it above margin + hysteresis,
    // after another program took memory only once that memory stayed free for a while
    void tick() {
        if (!elastic || lent) {
            return;
        }
        const int64_t t = ggml_time_us();
        if (t - t_tick < tick_us) {
            return;
        }
        t_tick = t;
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (!d.buf) {
                continue;
            }
            size_t free;
            size_t total;
            ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
            const int64_t change = governors[id].update(t, free);
            if (change == 0) {
                continue;
            }
            const int64_t before = slot_bytes_in_use((int32_t) id);
            resize_device((int32_t) id, before + change, change < 0);
            if (change > 0) {
                floor_warned[id] = false;
            } else if (!floor_warned[id] && slot_bytes_in_use((int32_t) id) == before) {
                floor_warned[id] = true;
                LLAMA_LOG_WARN("%s: only %.0f MiB of device memory are free and the elastic MoE cache is at its floor of %.0f MiB, expect a slowdown\n", __func__,
                        free/1024.0/1024.0, before/1024.0/1024.0);
            }
        }
    }

    // shrinks the cache on device dev by at least bytes, returns the bytes unmapped
    // a lent cache evicts nothing: it unmaps the banks that the borrower does not use, see drop_tail()
    size_t reclaim(ggml_backend_dev_t dev, size_t bytes) {
        if (!elastic) {
            return 0;
        }
        size_t res = 0;
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (!d.buf || ggml_backend_get_device(d.backend) != dev) {
                continue;
            }
            const size_t before = d.buf_size;
            if (lent && (int32_t) id == lent_dev) {
                lent_L = std::min(lent_L, GGML_PAD(lent_keep, vmm_gran));
                if (drop_off == SIZE_MAX) {
                    sync_mapping((int32_t) id); // gives back the holes mapped for the lend after the part in use
                }
                const size_t got = before - std::min(before, d.buf_size);
                if (res + got < bytes) {
                    drop_tail(d, bytes - res - got);
                }
                res += before - std::min(before, d.buf_size);
                governors[id].reclaimed();
                t_tick = ggml_time_us();
                continue;
            }
            // the granules at the ends of the holes stay mapped: ask for one more granule per bank
            int64_t extra = 0;
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    extra += (int64_t) (g.bank_offs.size()*vmm_gran);
                }
            }
            // the slots do not end at granules, so one pass may free less than asked: lower the target by the rest
            size_t  got    = 0;
            int64_t target = slot_bytes_in_use((int32_t) id) - extra;
            for (int pass = 0; pass < 8 && res + got < bytes && target > 0; ++pass) {
                target -= (int64_t) (bytes - res - got);
                resize_device((int32_t) id, target, true);
                got = before - std::min(before, d.buf_size);
            }
            res += got;
            governors[id].reclaimed();
            t_tick = ggml_time_us(); // the free memory is read again after the caller allocated
        }
        return res;
    }

    // pins the host experts of the cached layers for the device lookup, false if that is not possible
    // a read-only file view cannot be pinned on Windows, so the experts in a model file mapping are pinned in a copy-on-write view of it
    bool pin_experts(const llama_model & model) {
        auto fail = [&](const char * why) {
            LLAMA_LOG_WARN("%s: MoE cache device lookup is disabled: %s\n", __func__, why);
            unpin_experts();
            return false;
        };
        // per-tensor scales do not depend on the slot, per-expert scales are staged like the experts
        for (const group & g : groups) {
            size_t n_tensors = g.ref.size();
            for (const auto & rows : g.scale_rows) {
                n_tensors += (rows[0] > 0) + (rows[1] > 0);
            }
            if (n_tensors > GGML_CUDA_MOE_LOOKUP_MAX_TENSORS) {
                return fail("the experts have too many tensors");
            }
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                if (g.ref[ip]->nb[2] % 16 != 0) {
                    return fail("the expert size is not a multiple of 16 bytes");
                }
            }
        }
        void * (*register_mapped)(void *, size_t) = nullptr;
        for (const device & d : devices) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
            auto fn_reg   = (void * (*)(void *, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_register_mapped");
            auto fn_unreg = (void (*)(void *))           ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unregister_mapped");
            if (fn_reg == nullptr || fn_unreg == nullptr || (register_mapped != nullptr && fn_reg != register_mapped)) {
                return fail("it needs CUDA devices");
            }
            register_mapped   = fn_reg;
            unregister_mapped = fn_unreg;
        }

        // one span per host buffer, from the first to the last expert of the cached layers
        std::vector<std::pair<ggml_backend_buffer_t, std::pair<const char *, const char *>>> spans;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                for (const ggml_tensor * t : llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, nullptr)) {
                    const char * lo = (const char *) t->data;
                    const char * hi = lo + ggml_nbytes(t);
                    auto it = std::find_if(spans.begin(), spans.end(), [&](const auto & s) { return s.first == t->buffer; });
                    if (it == spans.end()) {
                        spans.push_back({ t->buffer, { lo, hi } });
                    } else {
                        it->second.first  = std::min(it->second.first, lo);
                        it->second.second = std::max(it->second.second, hi);
                    }
                }
            }
        }
        const size_t page = 4096;
        size_t total = 0;
        const int64_t t0 = ggml_time_us();
        for (const auto & [buf, range] : spans) {
            const char * lo = (const char *) ((uintptr_t) range.first & ~(uintptr_t) (page - 1));
            const char * hi = (const char *) GGML_PAD((uintptr_t) range.second, page);
            pinned_span ps = { lo, hi, nullptr, nullptr, false };
            ps.host = (char *) model.map_copy(lo, range.second); // the view covers whole pages, the file may end before hi
            ps.copy_view = ps.host != nullptr;
            if (ps.host == nullptr) {
                ps.host = const_cast<char *>(lo);
            }
            ps.dev = (char *) register_mapped(ps.host, hi - lo);
            if (ps.dev == nullptr) {
                if (ps.copy_view) {
                    model.unmap_copy(ps.host);
                }
                return fail("the host experts cannot be pinned");
            }
            pinned_spans.push_back(ps);
            total += hi - lo;
        }
        if (!pin_scales(model, register_mapped)) {
            return fail("the expert scales cannot be pinned");
        }
        LLAMA_LOG_INFO("%s: pinned %.2f GiB of host experts in %.1f s\n", __func__, total/1024.0/1024.0/1024.0, (ggml_time_us() - t0)/1e6);
        return true;
    }

    // copies the per-expert scales of the cached layers into one pinned host array, for the staged misses of the device lookup
    bool pin_scales(const llama_model & model, void * (*register_mapped)(void *, size_t)) {
        const size_t page = 4096;
        size_t n = 0;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                std::vector<llama_moe_cache_scales> scales;
                const auto experts = llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                layer & l = layers[il];
                l.scale_pin.assign(experts.size(), { SIZE_MAX, SIZE_MAX });
                for (size_t ip = 0; ip < experts.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (g.scale_rows[ip][k] > 0) {
                            l.scale_pin[ip][k] = n;
                            n += ggml_nelements(scales[ip][k]);
                        }
                    }
                }
            }
        }
        if (n == 0) {
            return true;
        }
        const size_t size = GGML_PAD(n*sizeof(float), page);
        scale_pin_buf.assign((size + 2*page)/sizeof(float), 0.0f);
        scale_pin_host = (float *) GGML_PAD((uintptr_t) scale_pin_buf.data(), page);
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                std::vector<llama_moe_cache_scales> scales;
                llama_moe_cache_layer_experts(model.layers[il], &model.w_scales, &scales);
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.scale_pin.size(); ++ip) {
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (l.scale_pin[ip][k] != SIZE_MAX) {
                            ggml_backend_tensor_get(scales[ip][k], scale_pin_host + l.scale_pin[ip][k], 0, ggml_nbytes(scales[ip][k]));
                        }
                    }
                }
            }
        }
        scale_pin_dev = (char *) register_mapped(scale_pin_host, size);
        if (scale_pin_dev == nullptr) {
            scale_pin_host = nullptr;
            scale_pin_buf.clear();
            return false;
        }
        return true;
    }

    // points the expert tensors of the pinned spans at the pinned copy, so the CPU, the staging and the uploads read one copy:
    // with a copy-on-write view, reading the original mapping too would keep two copies of the experts in memory
    void rebind_experts() {
        for (layer & l : layers) {
            for (ggml_tensor * t : l.experts) {
                const pinned_span * ps = span_of(t->data);
                if (ps == nullptr || ps->host == ps->lo) {
                    continue;
                }
                rebound.push_back({ t, t->data });
                t->data = ps->host + ((const char *) t->data - ps->lo);
            }
        }
    }

    void unpin_experts() {
        for (const auto & [t, data] : rebound) {
            t->data = data;
        }
        rebound.clear();
        for (const pinned_span & ps : pinned_spans) {
            unregister_mapped(ps.host);
            if (ps.copy_view) {
                model_ref->unmap_copy(ps.host);
            }
        }
        pinned_spans.clear();
        if (scale_pin_dev != nullptr) {
            unregister_mapped(scale_pin_host);
        }
        scale_pin_dev  = nullptr;
        scale_pin_host = nullptr;
        scale_pin_buf.clear();
        for (layer & l : layers) {
            l.scale_pin.clear();
        }
    }

    const pinned_span * span_of(const void * p) const {
        for (const pinned_span & ps : pinned_spans) {
            if ((const char *) p >= ps.lo && (const char *) p < ps.hi) {
                return &ps;
            }
        }
        return nullptr;
    }

    // the kernel params of each layer, once the banks are allocated
    void init_lookup_params() {
        lookup_params.assign(2*layers.size(), {});
        for (size_t il = 0; il < layers.size(); ++il) {
            layer & l = layers[il];
            if (l.ig < 0) {
                continue;
            }
            const group & g = groups[l.ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_cuda_moe_lookup_params & p = lookup_params[2*il];
            p.n_slots    = g.n_slots;
            p.n_zero     = n_zero;
            p.n_stage    = n_stage;
            p.tail_rank  = n_zero > 0 ? tail_rank : 0;
            p.tail_ratio = p.tail_rank > 0 ? tail_ratio : 0.0f;
            p.n_tensors  = (int32_t) l.experts.size();
            l.pinned.assign(l.experts.size(), nullptr);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const pinned_span * ps = span_of(l.experts[ip]->data);
                GGML_ASSERT(ps != nullptr);
                const size_t off = (const char *) l.experts[ip]->data - ps->lo;
                l.pinned[ip]       = (const uint8_t *) ps->host + off;
                p.src[ip]          = ps->dev + off;
                p.dst[ip]          = g.banks[ip]->data;
                p.expert_size[ip]  = l.experts[ip]->nb[2];
            }
            for (size_t ip = 0; ip < l.scale_pin.size(); ++ip) {
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (l.scale_pin[ip][k] == SIZE_MAX) {
                        continue;
                    }
                    GGML_ASSERT(p.n_tensors < GGML_CUDA_MOE_LOOKUP_MAX_TENSORS && g.scale_banks[ip][k] != nullptr);
                    p.src[p.n_tensors]         = scale_pin_dev + l.scale_pin[ip][k]*sizeof(float);
                    p.dst[p.n_tensors]         = g.scale_banks[ip][k]->data;
                    p.expert_size[p.n_tensors] = g.scale_rows[ip][k]*sizeof(float);
                    p.n_tensors++;
                }
            }
            ggml_cuda_moe_lookup_params & p1 = lookup_params[2*il + 1];
            p1 = p;
            p1.tail_rank  = 0;
            p1.tail_ratio = 0.0f;
        }
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
        unpin_experts();
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_min) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    // the contents of a new cache: the device buffers zeroed except for the scales, all slot maps empty
    void init_contents() {
        // zero and unfilled slots keep a unit input scale: activations are divided by it
        for (group & g : groups) {
            for (const auto & banks : g.scale_banks) {
                if (ggml_tensor * bank = banks[LLAMA_MOE_CACHE_SCALE_INPUT]) {
                    const std::vector<float> ones(ggml_nelements(bank), 1.0f);
                    ggml_backend_tensor_set(bank, ones.data(), 0, ggml_nbytes(bank));
                }
            }
        }

        for (const auto & [dst, src] : scalar_scales) {
            float v;
            ggml_backend_tensor_get(src, &v, 0, sizeof(v));
            ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
        }

        empty_slot_maps();
    }

    // drops the cached experts and their use statistics from the slot maps and the replacement policy
    void empty_slot_maps() {
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            g.lru.init(layers.size(), g.ref[0]->ne[2], g.n_slots, g.n_cap, lfu);
            for (int32_t il : g.layers) {
                if (layers[il].slot_map != nullptr) {
                    int32_t * slots = (int32_t *) layers[il].slot_map->data;
                    std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                    g.lru.slot_map[il] = slots;
                }
            }
        }
    }

    // whether lend() can map size bytes with the memory of the cache and the free memory
    bool can_lend(ggml_backend_buffer_type_t buft, size_t size) const {
        for (const device & d : devices) {
            if (d.buf && d.buft == buft && !lent && size <= ggml_backend_buffer_get_size(d.buf.get())) {
                if (!elastic) {
                    return true;
                }
                size_t free;
                size_t total;
                ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
                return GGML_PAD(size, vmm_gran) <= free + d.buf_size;
            }
        }
        return false;
    }

    ggml_backend_buffer_t lend(ggml_backend_buffer_type_t buft, size_t size, size_t keep_free, bool must) {
        for (device & d : devices) {
            if (d.buf && d.buft == buft && !lent && size <= ggml_backend_buffer_get_size(d.buf.get())) {
                const int32_t id = (int32_t) (&d - devices.data());
                size_t L    = ggml_backend_buffer_get_size(d.buf.get());
                size_t lack = 0; // the bytes of the banks after the lent part to give up
                if (elastic) {
                    // the lent part must be mapped: the holes in it are mapped too. If the memory is short, banks after
                    // it are unmapped first, even below the floor of the cache: nothing reads them until reset()
                    // on Windows the memory must be checked: a mapping above the free memory succeeds, and the driver
                    // then pages the device memory
                    const size_t need = GGML_PAD(size, vmm_gran);
                    const size_t hole = unmapped_before(id, need);
                    if (keep_free > 0) {
                        const size_t tail = d.buf_size - std::min(d.buf_size, need - hole);
                        size_t free;
                        size_t total;
                        ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
                        if (free < hole + keep_free) {
                            if (!must && free + tail < hole + keep_free) {
                                return nullptr;
                            }
                            lack = std::min(tail, hole + keep_free - free);
                        }
                    }
                    L = mapped_prefix(id);
                    if (lack > 0 || size > L) {
                        L = need;
                    }
                }
                lent_dev  = id;
                lent_L    = L;
                lent_keep = L;
                drop_off  = SIZE_MAX;
                // the slot maps are emptied now: no graph built while lent reads the banks
                if (pending) {
                    // the logs are dropped with the cached experts, but the lookups must be done with the banks
                    for (const device & dd : devices) {
                        if (dd.dlog != nullptr) {
                            ggml_backend_synchronize(dd.backend);
                        }
                    }
                    pending = false;
                }
                replay_due = false;
                saved_lru.clear();
                for (const group & g : groups) {
                    saved_lru.push_back(g.lru);
                }
                saved_maps.assign(layers.size(), {});
                for (size_t il = 0; il < layers.size(); ++il) {
                    if (const ggml_tensor * m = layers[il].slot_map) {
                        const int32_t * src = (const int32_t *) m->data;
                        saved_maps[il].assign(src, src + ggml_nelements(m));
                    }
                }
                empty_slot_maps();
                lent = true;
                if (elastic) {
                    drop_tail(d, lack);
                    if (!vmm_map(d.buf.get(), 0, L)) {
                        drop_tail(d, SIZE_MAX);
                        if (!vmm_map(d.buf.get(), 0, L)) {
                            reset(0);
                            return nullptr;
                        }
                    }
                    d.buf_size = vmm_mapped(d.buf.get());
                }
                return d.buf.get();
            }
        }
        return nullptr;
    }

    // unmaps `bytes` of the banks of the lent buffer from its end down, but not the lent part: reset() maps them again and
    // uploads their experts. Evicting the experts instead would slow the generation after the prefill
    void drop_tail(device & d, size_t bytes) {
        const int32_t id  = (int32_t) (&d - devices.data());
        const size_t size = ggml_backend_buffer_get_size(d.buf.get());
        const size_t end  = std::min(drop_off, size);
        const size_t kept = unmapped_before(id, end);
        const size_t off  = llama_moe_elastic_tail(GGML_PAD(lent_L, vmm_gran), end, vmm_gran, bytes,
                [&](size_t x) { return (end - x) - (kept - unmapped_before(id, x)); });
        if (off >= end) {
            return;
        }
        const size_t before = vmm_mapped(d.buf.get());
        vmm_unmap(d.buf.get(), off, end - off);
        d.buf_size = vmm_mapped(d.buf.get());
        if (d.buf_size == before) {
            return; // only holes
        }
        drop_off = off;
        LLAMA_LOG_INFO("%s: the elastic MoE cache gave back the %.2f MiB from %.2f MiB on (%.2f MiB lent), until the end of the batch\n", __func__,
                (before - d.buf_size)/1024.0/1024.0, off/1024.0/1024.0, lent_L/1024.0/1024.0);
    }

    // keeps the routing of a layer-major prefill while the memory is lent
    void count_prefill(int32_t il, const int32_t * ids, int32_t n_used, int64_t n_tokens) {
        if (!lent || !lfu || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || n_used <= 0) {
            return;
        }
        prefill_ids.resize(layers.size());
        prefill_ids[il].insert(prefill_ids[il].end(), ids, ids + (size_t) n_used*n_tokens);
        prefill_n_used = n_used;
    }

    // counts the prefill routing token by token across the layers, in the order of generation, so that the LFU counts
    // follow the prompt as if it had been generated: its experts beat the ones counted before and enter the cache
    void count_prefill_ids() {
        if (prefill_ids.empty()) {
            return;
        }
        const int64_t t0  = ggml_time_us();
        const size_t  n_u = prefill_n_used;
        size_t n_tokens = 0;
        for (const auto & v : prefill_ids) {
            n_tokens = std::max(n_tokens, v.size()/n_u);
        }
        for (size_t t = 0; t < n_tokens; ++t) {
            for (size_t il = 0; il < prefill_ids.size(); ++il) {
                const auto & v = prefill_ids[il];
                if ((t + 1)*n_u <= v.size()) {
                    group & g = groups[layers[il].ig];
                    if (g.n_slots > 0) {
                        g.lru.lfu_count_token((int32_t) il, v.data() + t*n_u, (int32_t) n_u);
                    }
                }
            }
        }
        prefill_ids.clear();
        LLAMA_LOG_DEBUG("%s: LFU counts of %zu prefill tokens in %.1f ms\n", __func__, n_tokens, (ggml_time_us() - t0)/1000.0);
    }

    // restores the cache as it was lent: the slots within the first `written` bytes of the lent buffers are cleared and their
    // experts uploaded again, and so are the experts of the banks unmapped by drop_tail(); the rest of the memory was not touched
    void reset(size_t written) {
        if (!lent) {
            return;
        }
        lent = false;
        const int64_t t0 = ggml_time_us();
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].lru = std::move(saved_lru[ig]);
        }
        saved_lru.clear();
        for (size_t il = 0; il < layers.size(); ++il) {
            if (ggml_tensor * m = layers[il].slot_map; m != nullptr && !saved_maps[il].empty()) {
                memcpy(m->data, saved_maps[il].data(), saved_maps[il].size()*sizeof(int32_t));
            }
        }
        saved_maps.clear();
        count_prefill_ids();

        const size_t dropped = drop_off; // the experts from this offset on are uploaded too
        drop_off = SIZE_MAX;
        written  = std::min(written, lent_L);

        // clear the banks in the written part while all of it is mapped: the slots not in use may be unmapped below
        for (const group & g : groups) {
            const device & d = devices[g.id];
            if (!d.buf || g.n_slots == 0 || g.id != lent_dev) {
                continue;
            }
            const char * end = (const char *) ggml_backend_buffer_get_base(d.buf.get()) + written;
            for (ggml_tensor * bank : g.banks) {
                const char * b0 = (const char *) bank->data;
                if (b0 < end) {
                    ggml_backend_tensor_memset(bank, 0, 0, std::min<size_t>(ggml_nbytes(bank), end - b0));
                }
            }
        }

        if (dropped != SIZE_MAX) {
            // the KV cache or other processes may have taken the memory meanwhile
            const device & d = devices[lent_dev];
            const size_t size = ggml_backend_buffer_get_size(d.buf.get());
            const size_t need = size - unmapped_before(lent_dev, size) + margin;
            size_t free;
            size_t total;
            ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
            if (free + d.buf_size < need) {
                resize_device(lent_dev, std::max<int64_t>(0, slot_bytes_in_use(lent_dev) - (int64_t) (need - free - d.buf_size)), true);
            }
            fit_mapping(lent_dev); // the memory mapped again is zero
        }

        // LLAMA_MOE_RESTORE_PAGE_IN=0 leaves the experts that are not in memory to the page faults of the uploads
        static const bool page_in = [] {
            const char * env = getenv("LLAMA_MOE_RESTORE_PAGE_IN");
            return !env || atoi(env) != 0;
        }();

        size_t n_restored = 0;
        size_t bytes      = 0;
        t_page_in_us = 0;
        for (const group & g : groups) {
            const device & d = devices[g.id];
            if (!d.buf || g.n_slots == 0 || g.id != lent_dev) {
                continue;
            }
            const char * lo = (const char *) ggml_backend_buffer_get_base(d.buf.get());
            const char * hi  = lo + written;
            const char * end = lo + ggml_backend_buffer_get_size(d.buf.get());
            for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                // the padding after the bank may hold the data of the borrower: the last row would read it
                if (ggml_backend_buffer_init_tensor(d.buf.get(), g.banks[ip]) != GGML_STATUS_SUCCESS) {
                    GGML_ABORT("%s: failed to clear the padding of an expert bank", __func__);
                }
                auto src = [&](const layer & l, int64_t e) { return (ip < l.pinned.size() ? l.pinned[ip] : (const uint8_t *) l.experts[ip]->data) + e*l.experts[ip]->nb[2]; };
                n_restored += restore_bank(g, d.backend, g.banks[ip], lo, hi, g.ref[ip]->nb[2], 0.0f, false, page_in, bytes, src);
                if (dropped != SIZE_MAX) {
                    n_restored += restore_bank(g, d.backend, g.banks[ip], lo + dropped, end, g.ref[ip]->nb[2], 0.0f, false, page_in, bytes, src);
                }
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        // in the head of the buffer: restored whole if drop_tail() reached it
                        restore_bank(g, d.backend, bank, lo, dropped < d.fixed_size ? end : hi, rows*sizeof(float), k == LLAMA_MOE_CACHE_SCALE_INPUT ? 1.0f : 0.0f, true, false, bytes,
                                [&](const layer & l, int64_t e) { return (const uint8_t *) (l.scales[ip][k].data() + e*rows); });
                    }
                }
            }
        }
        for (const auto & [dst, src] : scalar_scales) {
            float v;
            ggml_backend_tensor_get(src, &v, 0, sizeof(v));
            ggml_backend_tensor_set(dst, &v, 0, sizeof(v));
        }
        for (const device & d : devices) {
            if (d.dlog != nullptr) {
                ggml_backend_tensor_memset(d.dlog, 0, 0, ggml_nbytes(d.dlog)); // may have been overwritten
            }
            if (d.buf) {
                ggml_backend_synchronize(d.backend);
            }
        }
        if (elastic) {
            // the holes mapped for the lend are given back
            for (size_t id = 0; id < devices.size(); ++id) {
                if (devices[id].buf) {
                    fit_mapping((int32_t) id);
                }
            }
        }
        if (dev_lookup) {
            upload_maps();
        }
        maps_dirty = false;
        if (written > 0 || dropped != SIZE_MAX) {
            LLAMA_LOG_DEBUG("%s: MoE cache restored: %zu experts (%.2f MiB) uploaded again in %.1f ms, of which page-in %.1f ms\n", __func__,
                    n_restored, bytes/1024.0/1024.0, (ggml_time_us() - t0)/1000.0, t_page_in_us/1000.0);
        }
    }

    int64_t t_page_in_us = 0; // of the last restore

    // clears the part of a bank within [lo, hi) to fill (if clear: the slots not in use may be unmapped)
    // and uploads the cached experts of the slots it overlaps,
    // src(layer, expert) is the host data of a slot; returns the number of slots uploaded
    // page_in: the host data may be a file mapping that is not in memory, page it in with several threads before the upload,
    // in batches small enough to stay in memory until then
    template <typename F>
    size_t restore_bank(const group & g, ggml_backend_t backend, ggml_tensor * bank, const char * lo, const char * hi,
            size_t slot_size, float fill, bool clear, bool page_in, size_t & bytes, F && src) {
        const char * b0 = (const char *) bank->data;
        const char * i0 = std::max(b0, lo);
        const char * i1 = std::min(b0 + ggml_nbytes(bank), hi);
        if (i0 >= i1) {
            return 0;
        }
        const size_t off = i0 - b0;
        const size_t len = i1 - i0;
        if (!clear) {
            // the caller cleared the buffer
        } else if (fill == 0.0f) {
            ggml_backend_tensor_memset(bank, 0, off, len);
        } else {
            GGML_ASSERT(off % sizeof(float) == 0 && len % sizeof(float) == 0);
            const std::vector<float> v(len/sizeof(float), fill);
            ggml_backend_tensor_set(bank, v.data(), off, len);
        }
        const int64_t s0 = off/slot_size;
        const int64_t s1 = std::min<int64_t>(g.n_slots, (off + len + slot_size - 1)/slot_size);
        const int64_t step = page_in ? std::max<int64_t>(1, 256ll*1024*1024/slot_size) : std::max<int64_t>(1, s1 - s0);
        std::vector<std::pair<const void *, size_t>> ranges;
        size_t n = 0;
        for (int64_t sb = s0; sb < s1; sb += step) {
            const int64_t se = std::min(s1, sb + step);
            if (page_in) {
                ranges.clear();
                for (int64_t s = sb; s < se; ++s) {
                    const int32_t key = g.lru.key_of[s];
                    if (key >= 0 && layers[g.lru.key_layer(key)].pinned.empty()) {
                        ranges.emplace_back(src(layers[g.lru.key_layer(key)], g.lru.key_expert(key)), slot_size);
                    }
                }
                const int64_t t0 = ggml_time_us();
                llama_page_in(ranges);
                t_page_in_us += ggml_time_us() - t0;
            }
            for (int64_t s = sb; s < se; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key < 0) {
                    continue;
                }
                const layer & l = layers[g.lru.key_layer(key)];
                ggml_backend_tensor_set_async(backend, bank, src(l, g.lru.key_expert(key)), s*slot_size, slot_size);
                bytes += slot_size;
                n++;
            }
        }
        return n;
    }

    ggml_tensor * get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.scales[kind] : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        GGML_ASSERT(!lent && "the MoE cache memory is lent out");
        const int64_t t0 = timing_on ? ggml_time_us() : 0;
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        // if they are selected on another backend (e.g. the loop passes of inkling2_loop), sel is the copy made by the scheduler before this callback
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));

        // a copy of the 1D ids has no source to read the shape from
        const int32_t n_used = l.n_used;
        GGML_ASSERT(n_used > 0 && ggml_nelements(sel) % n_used == 0);
        const int64_t n_tokens = ggml_nelements(sel)/n_used;

        ids.resize(ggml_nelements(sel));
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));

        // the router weights for tail_ratio, only if this split does not compute them; otherwise the layer skips no tail misses
        const float * w = nullptr;
        const ggml_tensor * wt = has_cpu && tail_rank > 0 && tail_ratio > 0.0f && l.weights_lookup == lookup ? l.weights : nullptr;
        bool w_host = false;
        if (wt != nullptr) {
            const ggml_tensor * base = wt->view_src != nullptr ? wt->view_src : wt;
            bool ok = wt->type == GGML_TYPE_F32 && ggml_is_contiguous(wt) && ggml_nelements(wt) == ggml_nelements(sel) &&
                base->buffer != nullptr && wt->data != nullptr && (ggml_backend_buffer_is_host(base->buffer) ||
                ggml_backend_buffer_get_type(base->buffer) == ggml_backend_dev_buffer_type(ggml_backend_get_device(backend)));
            for (int i = 0; i < n_nodes && ok; ++i) {
                ok = ggml_graph_node(graph, i) != base;
            }
            if (ok) {
                wts.resize(ggml_nelements(wt));
                w_host = ggml_backend_buffer_is_host(base->buffer);
                if (!w_host) {
                    ggml_backend_tensor_get_async(backend, wt, wts.data(), 0, ggml_nbytes(wt));
                }
                w = wts.data();
            }
        }
        const int64_t t1 = timing_on ? ggml_time_us() : 0;
        ggml_backend_synchronize(backend);
        if (w_host) {
            ggml_backend_tensor_get(wt, wts.data(), 0, ggml_nbytes(wt));
        }
        const int64_t t2 = timing_on ? ggml_time_us() : 0;

        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_cap ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit  = 0;
        size_t n_skip = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), n_tokens, n_used, n_zero, has_cpu, n_cpu,
                has_cpu && (tail_ratio <= 0.0f || w != nullptr) ? tail_rank : 0, w, tail_ratio, fills, cpu, n_hit, n_skip)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        const int64_t t3 = timing_on ? ggml_time_us() : 0;

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const uint8_t * src_data = ip < l.pinned.size() ? l.pinned[ip] : (const uint8_t *) w->data;
                ggml_backend_tensor_set_async(backend, bank, src_data + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                bytes += n*expert_size;
                for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                    if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                        const int64_t rows = g.scale_rows[ip][k];
                        const size_t scale_size = rows*sizeof(float);
                        ggml_backend_tensor_set_async(backend, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                        bytes += n*scale_size;
                    }
                }
                i += n;
            }
        }

        const int64_t t4 = timing_on ? ggml_time_us() : 0;

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size() + n_skip;
        st.cpu    += cpu.size();
        st.skip   += n_skip;
        st.bytes  += bytes;

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));

        if (timing_on && &st == &stats_small) {
            const int64_t t5 = ggml_time_us();
            tm.pre += t1 - t0; tm.sync += t2 - t1; tm.plan += t3 - t2; tm.upload += t4 - t3; tm.tail += t5 - t4;
            tm.calls++;
        }

        return true;
    }

    // the device lookup of layer il for ids (1D), nullptr if the layer uses the host lookup for this graph
    // tail: the layer may skip tail misses (like the host lookup with a CPU part), weights for the tail ratio
    ggml_tensor * build_device_lookup(const llm_graph_context & g, int32_t il, ggml_tensor * ids, ggml_tensor * selected_experts,
            ggml_tensor * weights, bool tail);

    // before each graph: fetches the device lookup logs of the previous graph and clears them for the next one
    // the previous graph has finished by now (its outputs were read), so the synchronization does not wait for the GPU
    // the logs are replayed by launched() while the next graph runs: that graph looks up the slot maps uploaded before
    // the previous replay, its misses are staged again; the fills and the new slot maps follow it in the stream
    void prepare() {
        tick();
        if (!dev_lookup) {
            maps_dirty = false; // the host lookups copy the slot maps
            return;
        }
        if (replay_due) {
            // launched() was not called for the previous graph
            replay_due = false;
            replay();
            upload_maps();
        }
        if (pending) {
            pending = false;
            for (size_t id = 0; id < devices.size(); ++id) {
                const device & d = devices[id];
                if (d.dlog != nullptr) {
                    ggml_backend_synchronize(d.backend);
                    ggml_backend_tensor_get(d.dlog, dlog_host.data() + id*layers.size()*GGML_CUDA_MOE_LOOKUP_LOG, 0, ggml_nbytes(d.dlog));
                }
            }
            replay_due = true;
        }
        if (lent) {
            replay_due = false;
            return;
        }
        if (!replay_due || maps_dirty) {
            // after a shrink, the device maps must not point at the unmapped slots
            upload_maps();
            maps_dirty = false;
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.dlog != nullptr) {
                dlog_zero.resize(layers.size()*GGML_CUDA_MOE_LOOKUP_LOG);
                ggml_backend_tensor_set_async(d.backend, d.dlog, dlog_zero.data(), 0, ggml_nbytes(d.dlog));
            }
        }
        pending = true;
    }

    // after a graph was launched: replays the logs fetched by prepare(), the uploads are ordered after the graph
    void launched() {
        if (!replay_due) {
            return;
        }
        replay_due = false;
        replay();
        upload_maps();
    }

    void upload_maps() {
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.dmap == nullptr) {
                continue;
            }
            int32_t * dst = dmap_host.data() + id*layers.size()*dmap_stride;
            for (size_t il = 0; il < layers.size(); ++il) {
                const layer & l = layers[il];
                if (l.ig >= 0 && groups[l.ig].id == (int32_t) id && l.slot_map != nullptr) {
                    memcpy(dst + il*dmap_stride, l.slot_map->data, ggml_nbytes(l.slot_map));
                }
            }
            // a pageable source is staged before the call returns, the host copy may change afterwards
            ggml_backend_tensor_set_async(d.backend, d.dmap, dst, 0, ggml_nbytes(d.dmap));
        }
    }

    // the cache decisions for the logged device lookups, in layer order like the graph: the misses staged by the kernel that plan()
    // caches are uploaded to their slots from the pinned memory, the others stay out of the cache ("cpu" in the stats)
    // the kernel looked up the slot maps as uploaded, so a hit can be replayed as a miss if an earlier layer of the same group
    // evicted it here: the expert is then uploaded again, the results are not affected
    void replay() {
        for (size_t il = 0; il < layers.size(); ++il) {
            layer & l = layers[il];
            if (l.ig < 0 || l.n_used <= 0) {
                continue;
            }
            group & g = groups[l.ig];
            const int32_t * lg = dlog_host.data() + ((size_t) g.id*layers.size() + il)*GGML_CUDA_MOE_LOOKUP_LOG;
            const int32_t n_ids = lg[0];
            if (n_ids <= 0) {
                continue;
            }
            GGML_ASSERT(n_ids <= GGML_CUDA_MOE_LOOKUP_MAX_IDS && n_ids % l.n_used == 0);
            const int32_t n_used   = l.n_used;
            const int64_t n_tokens = n_ids/n_used;
            ids.assign(lg + 1, lg + 1 + n_ids);

            const ggml_cuda_moe_lookup_params & p = lookup_params[2*il + l.dev_variant];
            const float * w = nullptr;
            if (p.tail_ratio > 0.0f) {
                wts.resize(n_ids);
                memcpy(wts.data(), lg + 1 + GGML_CUDA_MOE_LOOKUP_MAX_IDS, n_ids*sizeof(float));
                w = wts.data();
            }
            if (trace != nullptr) {
                write_trace((int32_t) il, n_used);
            }

            const bool has_cpu = n_zero > 0;
            const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_cap ? cpu_share_q : 0;
            auto n_cpu = [&](size_t n_miss) {
                const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
                l.cpu_acc = acc & 0xffff;
                return (size_t) (acc >> 16);
            };
            size_t n_hit  = 0;
            size_t n_skip = 0;
            if (!g.lru.plan((int32_t) il, ids.data(), ids.size(), n_tokens, n_used, n_zero, has_cpu, n_cpu, p.tail_rank, w, tail_ratio,
                    fills, cpu, n_hit, n_skip)) {
                GGML_ABORT("the MoE cache is too small for the experts selected in layer %zu", il);
            }

            ggml_backend_t be = devices[g.id].backend;
            size_t bytes = 0;
            size_t expert_bytes = 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                ggml_tensor * bank = g.banks[ip];
                const size_t expert_size = l.experts[ip]->nb[2];
                expert_bytes += expert_size;
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    ggml_backend_tensor_set_async(be, bank, l.pinned[ip] + fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size);
                    bytes += n*expert_size;
                    for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                        if (ggml_tensor * scale_bank = g.scale_banks[ip][k]) {
                            const int64_t rows = g.scale_rows[ip][k];
                            const size_t scale_size = rows*sizeof(float);
                            ggml_backend_tensor_set_async(be, scale_bank, l.scales[ip][k].data() + fills[i].expert*rows, fills[i].slot*scale_size, n*scale_size);
                            bytes += n*scale_size;
                        }
                    }
                    i += n;
                }
            }
            stats_dev.hits   += n_hit;
            stats_dev.misses += fills.size() + cpu.size() + n_skip;
            stats_dev.cpu    += cpu.size();
            stats_dev.skip   += n_skip;
            stats_dev.bytes  += bytes;
            dev_staged_bytes += (fills.size() + cpu.size())*expert_bytes;
        }
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache_dyn: %s: hits = %zu, misses = %zu (%zu on the CPU, %zu skipped), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, st.skip, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        log("ubatch <= 8", stats_small);
        if (const size_t n = stats_dev.hits + stats_dev.misses; n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache_dyn: device lookup: hits = %zu, misses = %zu (%zu not cached, %zu skipped), hit rate = %.2f%%, staged = %.2f MiB, uploaded = %.2f MiB\n",
                stats_dev.hits, stats_dev.misses, stats_dev.cpu, stats_dev.skip, 100.0*stats_dev.hits/n, dev_staged_bytes/1024.0/1024.0, stats_dev.bytes/1024.0/1024.0);
        }
        if (timing_on && tm.calls > 0) {
            LLAMA_LOG_INFO("llama_moe_cache_dyn: timing (ubatch <= 8): %zu calls, ms total: pre %.1f, sync %.1f, plan %.1f, upload %.1f, tail %.1f\n",
                tm.calls, tm.pre/1e3, tm.sync/1e3, tm.plan/1e3, tm.upload/1e3, tm.tail/1e3);
        }
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache_dyn: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

// the elastic caches alive, for llama_moe_cache_reclaim
static std::mutex g_moe_elastic_mutex;
static std::vector<llama_moe_cache_dyn *> g_moe_elastic;

llama_moe_cache_dyn::llama_moe_cache_dyn(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, int32_t tail_rank, float tail_ratio, int32_t policy, bool device_lookup, bool elastic) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, tail_rank, tail_ratio, policy, device_lookup, elastic)) {
    if (pimpl->elastic) {
        std::lock_guard<std::mutex> lock(g_moe_elastic_mutex);
        g_moe_elastic.push_back(this);
    }
}

size_t llama_moe_cache_reclaim(ggml_backend_buffer_type_t buft, size_t bytes) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (dev == nullptr || bytes == 0) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(g_moe_elastic_mutex);
    size_t res = 0;
    for (llama_moe_cache_dyn * c : g_moe_elastic) {
        if (res < bytes) {
            res += c->pimpl->reclaim(dev, bytes - res);
        }
    }
    return res;
}

bool llama_moe_cache_dyn::supports(const llama_model & model) {
    std::unordered_set<const ggml_tensor *> seen;
    for (const auto & layer : model.layers) {
        for (const ggml_tensor * t : llama_moe_cache_layer_experts(layer)) {
            if (!seen.insert(t).second) {
                return false;
            }
        }
    }
    return !llama_moe_cache::required(model);
}

size_t llama_moe_cache_dyn::lent_size() const {
    return pimpl->lent ? pimpl->lent_L : 0;
}

size_t llama_moe_cache_dyn::lend_extra(ggml_backend_buffer_type_t buft, size_t size) const {
    if (pimpl->elastic && !pimpl->lent) {
        for (size_t id = 0; id < pimpl->devices.size(); ++id) {
            const auto & d = pimpl->devices[id];
            if (d.buf && d.buft == buft && size <= ggml_backend_buffer_get_size(d.buf.get())) {
                return pimpl->unmapped_before((int32_t) id, size);
            }
        }
    }
    return 0;
}

void llama_moe_cache_dyn::lent_use(size_t size) {
    if (pimpl->lent) {
        pimpl->lent_keep = std::min(size, pimpl->lent_L);
    }
}

void llama_moe_cache_dyn::prepare() {
    pimpl->prepare();
}

void llama_moe_cache_dyn::launched() {
    pimpl->launched();
}

llama_moe_cache_dyn::~llama_moe_cache_dyn() {
    std::lock_guard<std::mutex> lock(g_moe_elastic_mutex);
    g_moe_elastic.erase(std::remove(g_moe_elastic.begin(), g_moe_elastic.end(), this), g_moe_elastic.end());
}

ggml_tensor * llama_moe_cache_dyn::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

static const char llama_moe_cache_lookup_op[] = "llama_moe_cache_lookup";

ggml_tensor * llama_moe_cache_dyn::impl::build_device_lookup(const llm_graph_context & g, int32_t il, ggml_tensor * ids, ggml_tensor * selected_experts,
        ggml_tensor * weights, bool tail) {
    const int64_t n_used   = selected_experts->ne[0];
    const int64_t n_tokens = selected_experts->ne[1];
    if (!dev_lookup || lent || n_tokens > max_dev_tokens || ggml_nelements(ids) > n_stage || lookup_params[2*il].n_tensors == 0) {
        return nullptr;
    }
    layer & l = layers[il];
    const device & d = devices[groups[l.ig].id];
    ggml_context * ctx0 = g.ctx0;

    // the skip of tail misses needs the router weights for a tail ratio, like the host lookup it is off without them
    int32_t variant = tail ? 0 : 1;
    ggml_tensor * w = nullptr;
    if (variant == 0 && lookup_params[2*il].tail_ratio > 0.0f) {
        if (weights != nullptr && weights->type == GGML_TYPE_F32 && ggml_nelements(weights) == ggml_nelements(ids)) {
            w = ggml_is_contiguous(weights) ? weights : ggml_cont(ctx0, weights);
            w = ggml_reshape_1d(ctx0, w, ggml_nelements(w));
        } else {
            variant = 1;
        }
    }

    ggml_tensor * map = ggml_view_1d(ctx0, d.dmap, d.dmap->ne[0], il*d.dmap->nb[1]);
    ggml_tensor * log = ggml_view_1d(ctx0, d.dlog, d.dlog->ne[0], il*d.dlog->nb[1]);
    ggml_tensor * args[4] = { ids, map, log, w };
    ggml_tensor * slots = ggml_custom_4d(ctx0, GGML_TYPE_I32, n_used, n_tokens, 1, 1, args, w != nullptr ? 4 : 3, nullptr, 1,
        (void *) llama_moe_cache_lookup_op);
    const ggml_cuda_moe_lookup_params * p = &lookup_params[2*il + variant];
    memcpy(&slots->op_params[GGML_INTERNAL_OP_PARAMS], &p, sizeof(p));
    if (!ggml_backend_supports_op(d.backend, slots)) {
        return nullptr;
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, d.backend);
    g.cb(slots, "ffn_moe_slots", il);

    l.n_used      = (int32_t) n_used;
    l.dev_variant = variant;
    ggml_build_forward_expand(g.gf, slots);
    return slots;
}

llama_moe_cache_lookup llama_moe_cache_dyn::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * w_s = g.get_weight_scale(w) ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT) : nullptr;
        ggml_tensor * x_s = g.get_input_scale(w)  ? pimpl->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT)  : nullptr;
        ggml_tensor * b   = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps || layer.weight_before_ffn ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id_ext(ctx0, experts, b, selected_experts, w_s, x_s))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the views of the cached experts and of their scales go into the graph before their matmuls: a view between the gate
    // and up matmuls would keep the backends from fusing them with the GLU (fusion matches consecutive nodes)
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w != nullptr) {
            ggml_build_forward_expand(g.gf, pimpl->get_experts(w));
            for (int k = 0; k < LLAMA_MOE_CACHE_SCALE_COUNT; ++k) {
                if (ggml_tensor * s = pimpl->get_scales(w, (llama_moe_cache_scale) k)) {
                    ggml_build_forward_expand(g.gf, s);
                }
            }
        }
    }

    if (ggml_tensor * slots = pimpl->build_device_lookup(g, il, ids, selected_experts, cpu_part ? layer.weights : nullptr, cpu_part)) {
        return { il, slots, nullptr };
    }

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    pimpl->layers[il].n_used = (int32_t) selected_experts->ne[0];
    pimpl->layers[il].weights        = layer.weights;
    pimpl->layers[il].weights_lookup = slots;

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache_dyn::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        // the device would wait for the misses here, so it also computes what does not need them
        for (ggml_tensor * t : g.moe_overlap) {
            ggml_build_forward_expand(g.gf, t);
        }
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

ggml_tensor * llama_moe_cache_dyn::get_scales(const ggml_tensor * w, llama_moe_cache_scale kind) const {
    return pimpl->get_scales(w, kind);
}

bool llama_moe_cache_dyn::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache_dyn::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

bool llama_moe_cache_dyn::can_lend(ggml_backend_buffer_type_t buft, size_t size) const {
    return pimpl->can_lend(buft, size);
}

ggml_backend_buffer_t llama_moe_cache_dyn::lend(ggml_backend_buffer_type_t buft, size_t size, size_t keep_free, bool must) {
    return pimpl->lend(buft, size, keep_free, must);
}

void llama_moe_cache_dyn::reset(size_t written) {
    pimpl->reset(written);
}

bool llama_moe_cache_dyn::counts_prefill() const {
    return pimpl->lent && pimpl->lfu;
}

void llama_moe_cache_dyn::count_prefill(int32_t il, const int32_t * ids, int32_t n_used, int64_t n_tokens) {
    pimpl->count_prefill(il, ids, n_used, n_tokens);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache_dyn::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
