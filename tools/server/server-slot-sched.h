#pragma once

#include "server-common.h"
#include "server-task.h"

#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();
};

// snapshots of the prompt prefixes that different conversations share (the tools and the system prompt of an agent
// harness): a new conversation starts from the snapshot instead of processing the prefix again
// a prompt cache entry does not serve here: it holds a whole conversation, and it is skipped when the shared part
// is a small fraction of it
struct server_prefix_cache {
    // the conversations remembered to find where a new one branches off
    static constexpr size_t n_heads_max = 32;

    // tokens remembered per conversation, a shared prefix is not longer
    static constexpr size_t n_head_tokens_max = 65536;

    // a snapshot this close before a branch point is used instead of a new one at the branch point
    static constexpr size_t n_close_tokens = 512;

    // a snapshot is taken this far before the branch point: the sessions of an agent differ from the first words of the
    // user message, and the next one may branch off a few tokens earlier than the two that set the point
    static constexpr size_t n_branch_backoff = 64;

    server_prefix_cache(int32_t limit_size_mib, int32_t min_tokens) {
        this->limit_size = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->min_tokens = min_tokens;
    }

    // the most recently used last
    std::list<server_prompt_cache_state> states;

    // the beginnings of the recent conversations, the most recent last
    std::list<server_tokens> heads;

    // in bytes
    size_t limit_size = 0;

    // the shortest prefix worth a snapshot
    int32_t min_tokens = 0;

    size_t size() const;

    // the longest snapshot that is a prefix of `tokens` with at least one token after it, nullptr if none
    // the snapshot becomes the most recently used
    const server_prompt_cache_state * find(const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora);

    // remember the prompt of a new task
    // returns where to take a snapshot (a little before the branch point) if that is worth it, 0 otherwise
    // a prompt that continues a remembered conversation replaces it and returns 0
    int32_t observe(const server_tokens & tokens);

    // a new entry for `prompt` with empty state buffers of these sizes, nullptr if it does not fit the limit
    // evicts the least recently used snapshots to make room
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft);
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
