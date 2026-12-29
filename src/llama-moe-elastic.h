#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// the sizing of an elastic MoE cache (see llama-moe-cache.cpp), without the cache itself so that it can be tested

// a group of layers that share expert slots
struct llama_moe_elastic_group {
    double  share;      // relative size of its experts, > 0
    size_t  slot_bytes; // the bytes of one slot
    int32_t n_min;      // limits of its slots
    int32_t n_max;
};

// the slots of each group so that they take at most `bytes` together, in proportion to the shares
// a group held at a limit leaves the difference to the others; all groups are at n_min if `bytes` is below their floors
inline std::vector<int32_t> llama_moe_elastic_split(const std::vector<llama_moe_elastic_group> & groups, int64_t bytes) {
    std::vector<int32_t> res(groups.size());
    // sets res for a budget of level*share per group, returns the bytes taken
    auto fill = [&](double level) {
        int64_t sum = 0;
        for (size_t i = 0; i < groups.size(); ++i) {
            const auto & g = groups[i];
            res[i] = (int32_t) std::clamp(level*g.share/g.slot_bytes, (double) g.n_min, (double) g.n_max);
            sum += (int64_t) res[i]*(int64_t) g.slot_bytes;
        }
        return sum;
    };
    double hi = 0.0;
    for (const auto & g : groups) {
        hi = std::max(hi, (g.n_max + 1.0)*g.slot_bytes/g.share);
    }
    if (fill(hi) <= bytes) {
        return res;
    }
    double lo = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double mid = 0.5*(lo + hi);
        (fill(mid) <= bytes ? lo : hi) = mid;
    }
    fill(lo);
    return res;
}

// the highest multiple of gran in [lo, end] from which at least `bytes` bytes are mapped up to `end`, lo if there are fewer
// lo and end are multiples of gran, mapped(x) returns the bytes mapped in [x, end)
template <typename F>
size_t llama_moe_elastic_tail(size_t lo, size_t end, size_t gran, size_t bytes, F && mapped) {
    if (bytes == 0 || lo >= end) {
        return end;
    }
    size_t a = 0; // in granules from lo: enough bytes are mapped from a on (or a is 0), not enough from b on
    size_t b = (end - lo)/gran;
    while (b - a > 1) {
        const size_t mid = a + (b - a)/2;
        (mapped(lo + mid*gran) >= bytes ? a : b) = mid;
    }
    return lo + a*gran;
}

// decides from the free device memory when the cache of a device shrinks or grows, to keep `margin` bytes free
// on Windows the free memory follows the budget of the process, which jumps while another program uses the GPU in turns with it:
// after such a program took memory, the cache grows only once the free memory stayed high for calm_us
struct llama_moe_elastic_governor {
    static constexpr int64_t calm_us = 10000000;
    static constexpr int64_t gap_us  =  1000000; // the longest interval between two updates counted as calm: nothing is known about an idle time
    static constexpr int64_t own_us  =  3000000; // the process may allocate more in steps after a reclaim, e.g. during its first request

    size_t margin     = 0;
    size_t hysteresis = 0;

    bool    held     = false; // another program took memory, the growth waits for a calm period
    int64_t own      = 0;     // the time left in which low free memory is due to the process itself, counted like the calm time
    int64_t t_last   = 0;
    int64_t calm     = -1;    // the calm time so far, -1 if the last update was not calm
    size_t  free_min = 0;     // the least free memory during it

    // the cache gave memory to an allocation of this process: low free memory at the next update
    // and for own_us of updates is not due to another program
    void reclaimed() {
        own = own_us;
    }

    // returns the bytes to add to the cache (< 0: to remove), 0 to keep it
    int64_t update(int64_t t_us, size_t free) {
        const int64_t dt = std::min(t_us - t_last, gap_us);
        const bool was_own = own > 0;
        t_last = t_us;
        own    = std::max<int64_t>(0, own - dt);
        if (free < margin/2) {
            held = held || !was_own;
            calm = -1;
            return (int64_t) free - (int64_t) margin;
        }
        if (free <= margin + hysteresis) {
            calm = -1;
            return 0;
        }
        if (held) {
            free_min = calm < 0 ? free : std::min(free_min, free);
            calm     = calm < 0 ? 0    : calm + dt;
            if (calm < calm_us) {
                return 0;
            }
            held = false;
            calm = -1;
            free = free_min;
        }
        return (int64_t) free - (int64_t) margin;
    }
};
