#pragma once

#include "server-common.h"
#include "server-task.h"

#include <filesystem>
#include <list>
#include <memory>
#include <optional>
#include <string>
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

    // where the last user message starts, -1 = unknown
    // a chat template may drop the reasoning of the previous turn, the next prompt then branches off after this point
    int32_t n_tokens_user = -1;

    // tokens before the first user message (the system prompt), -1 if not known
    // the disk cache keeps a checkpoint there, other prompts with the same system prompt can use it
    int32_t n_system = -1;
    int32_t last_user_pos = -1;
    int32_t last_user_end = -1;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        n_tokens_user = -1;
        n_system = -1;
        last_user_pos = -1;
        last_user_end = -1;
    }

    int n_tokens() const {
        return tokens.size();
    }

    // drop the oldest checkpoints beyond n_max, returns how many
    // the last one that is not past the start of the last user message is dropped only when n_max is 0
    // the memory of a checkpoint is freed when the prompt cache does not hold it either
    size_t trim_checkpoints(size_t n_max);

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            n_tokens_user,
            n_system,
            last_user_pos,
            last_user_end,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;

    int32_t get_shareable_prefix(const server_tokens & input, bool exact) const;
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

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for unreadable files and other compat ids, these still count towards the size limit
    server_tokens tokens;
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // shorter prompts are not saved, and a file is not read to gain fewer tokens than this
    int32_t min_tokens = 0;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora;

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    bool save(const server_prompt_cache_state & state);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share over min_tokens more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // f_keep_min: fraction of the slot or RAM prompt kept by the best match so far
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state, float f_keep_min = -1.0f);

    // same match as load(), but only among the files that are already known: the directory is not accessed
    bool has_better(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, float f_keep_min);

    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string compat;
    size_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    std::string lock_path;
    std::filesystem::file_time_type dir_mtime = std::filesystem::file_time_type::min();

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params, uint64_t id_tgt, std::optional<uint64_t> id_dft);

struct server_prompt_cache {
    // a shorter prompt is cheap to process again, so it never pushes out a longer one
    static constexpr int n_tokens_short = 2048;

    // when the cache is full, the entries lose all but this many checkpoints before any entry is removed
    static constexpr size_t n_checkpoints_full = 2;

    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        set_limit(1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib));
        this->limit_tokens = limit_tokens;
    }

    // the configured limit in bytes, 0 = no limit
    // to lower the limit for a while, change just limit_size
    void set_limit(size_t size) {
        limit_size     = size;
        limit_size_max = size > 0 ? size : SIZE_MAX;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in bytes, the last long prompt may take this much on its own when limit_size is lowered for a while
    size_t limit_size_max = SIZE_MAX;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    // a new entry for `prompt` with empty state buffers of these sizes, nullptr if it is not worth it or does not fit
    // next: the entry that is loaded right after this one is saved, it stays and does not count towards the limit
    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft, const server_prompt_cache_state * next = nullptr);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp, float & f_keep_best) const;

    // true if load() can find a better starting point than `prompt`, in the RAM or on disk
    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

private:
    void save_to_disk(const server_prompt_cache_state & state);

    void pop_oldest();

private:
    // the functions below bring the size of the entries other than `next` down to `size_max`

    size_t size_without(const server_prompt_cache_state * next) const;

    // drop checkpoints, the oldest entries first
    void trim(size_t size_max, const server_prompt_cache_state * next);

    // remove entries: the short prompts first, then the long ones if `evict_long`, the oldest first
    // returns false if that is not enough
    bool evict(size_t size_max, bool evict_long, const server_prompt_cache_state * next);
};

// decides how much RAM the prompt cache and the context checkpoints may take while other programs need it
// only makes decisions, the caller applies `limit_size` and `n_checkpoints_max()`
struct server_ram_guard {
    static constexpr uint64_t GiB = 1024ull*1024ull*1024ull;

    static constexpr uint64_t avail_low      = 4*GiB; // lower the cache limit below this
    static constexpr uint64_t avail_critical = 2*GiB; // also keep only the last checkpoints below this
    static constexpr uint64_t avail_high     = 8*GiB; // return the limits above this

    static constexpr int64_t t_hold_ms    =  2*1000; // a shortage must last this long, also between two steps
    static constexpr int64_t t_restore_ms = 60*1000;
    static constexpr int64_t t_check_ms   =     500;

    static constexpr size_t limit_floor = 1*GiB;
    static constexpr size_t limit_step  = 1*GiB;

    static constexpr size_t n_checkpoints_low = 2;

    // limit_size: the configured limit of the prompt cache in bytes, 0 = no limit
    explicit server_ram_guard(size_t limit_size = 0) : limit_size(limit_size), limit_size_max(limit_size) {}

    // the limit of the prompt cache for now, in bytes, 0 = no limit
    size_t limit_size;

    // the shortage is critical, keep only the last checkpoints
    bool few_checkpoints = false;

    // is anything lowered now
    bool active() const {
        return few_checkpoints || limit_size != limit_size_max;
    }

    size_t n_checkpoints_max(size_t n_configured) const {
        return few_checkpoints && n_configured > n_checkpoints_low ? n_checkpoints_low : n_configured;
    }

    // avail: available RAM in bytes, 0 = unknown, then nothing is decided
    // used: the current size of the prompt cache in bytes
    // returns true if a decision has changed
    bool update(int64_t t_ms, uint64_t avail, size_t used);

private:
    size_t limit_size_max;

    // since when the available RAM is past the threshold, -1 = it is not
    int64_t t_low      = -1;
    int64_t t_critical = -1;
    int64_t t_high     = -1;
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
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    int32_t n_ctx = 0;

    // the slot runs a task whose prompt a new task can copy, see select_donor()
    bool can_donate = false;

    // tokens of the task that are processed, -1 if the task has not started yet
    int32_t n_task_done = -1;
    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// a busy slot that has, or will have, the start of the prompt of a new task
struct server_slot_donor {
    int id_slot = -1; // -1 if there is none

    // tokens shared with the new task, the task waits until the donor has them
    int32_t n_tokens = 0;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // a donor must give at least this many tokens more than the slot of the task already has
    int32_t n_donor_min = 256;

    // another conversation takes the slot: its state is saved only if at least this many tokens would be lost
    int32_t n_save_min = 256;

    // the memory can only be copied as a whole: the donor must end a batch exactly at the end of the shared tokens
    bool donor_exact = false;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    // no slot while a request is paused
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // id_slot: the slot of the task
    // n_have: tokens of the task that its slot already has
    server_slot_donor select_donor(const std::vector<server_slot_info> & slots, const server_task & task, int id_slot, int32_t n_have) const;
    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
