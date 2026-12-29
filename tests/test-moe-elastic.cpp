#include "testing.h"

#include "../src/llama-moe-elastic.h"

#include <cstdint>
#include <vector>

static constexpr int64_t MiB = 1024*1024;

using groups_t = std::vector<llama_moe_elastic_group>;

static int64_t bytes_of(const groups_t & groups, const std::vector<int32_t> & n) {
    int64_t res = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        res += n[i]*(int64_t) groups[i].slot_bytes;
    }
    return res;
}

// groups of different numbers of layers with the same floor, like a model with mixed quantization types
static groups_t mixed_groups() {
    const int64_t slot = 1720*1024;
    groups_t res;
    for (int32_t n_layer : { 4, 8, 6, 7, 6, 6, 4, 3, 3 }) {
        res.push_back({ (double) n_layer, (size_t) slot, 320, n_layer*152 });
    }
    res.push_back({ 1.0, (size_t) slot, 142, 142 });
    return res;
}

static void test_split(testing & t) {
    const groups_t groups = mixed_groups();
    std::vector<int32_t> lo;
    std::vector<int32_t> hi;
    for (const auto & g : groups) {
        lo.push_back(g.n_min);
        hi.push_back(g.n_max);
    }
    const int64_t floor = bytes_of(groups, lo);
    const int64_t full  = bytes_of(groups, hi);

    t.test("hits the target", [&](testing & t) {
        // one slot per group may be lost to rounding
        const int64_t slack = (int64_t) (groups.size()*groups[0].slot_bytes);
        for (int64_t target = floor; target <= full; target += 97*MiB) {
            const int64_t got = bytes_of(groups, llama_moe_elastic_split(groups, target));
            t.assert_true("not above the target", got <= target);
            t.assert_true("not far below it",     got >= target - slack);
        }
    });

    t.test("limits", [&](testing & t) {
        t.assert_true("floor", llama_moe_elastic_split(groups, floor - MiB) == lo);
        t.assert_true("negative", llama_moe_elastic_split(groups, -MiB) == lo);
        t.assert_true("full", llama_moe_elastic_split(groups, full + MiB) == hi);
        t.assert_true("empty", llama_moe_elastic_split({}, MiB).empty());
    });

    t.test("proportional between the limits", [&](testing & t) {
        const groups_t g = { { 1.0, 100, 0, 1000 }, { 3.0, 100, 0, 1000 }, { 2.0, 200, 0, 1000 } };
        const auto n = llama_moe_elastic_split(g, 60000);
        t.assert_true("shares", n[0] >= 99 && n[0] <= 100 && n[1] >= 299 && n[1] <= 300 && n[2] >= 99 && n[2] <= 100);
    });
}

static void test_governor(testing & t) {
    const int64_t tick = 500000;

    auto make = []() {
        llama_moe_elastic_governor g;
        g.margin     = 512*MiB;
        g.hysteresis = 256*MiB;
        return g;
    };

    t.test("thresholds", [&](testing & t) {
        auto g = make();
        t.assert_equal("grows at once at the start", 1000*MiB, g.update(1*tick, 1512*MiB));
        t.assert_equal("keeps inside the band",      int64_t(0), g.update(2*tick, 768*MiB));
        t.assert_equal("keeps inside the band",      int64_t(0), g.update(3*tick, 256*MiB));
        t.assert_equal("shrinks to the margin",      -412*MiB, g.update(4*tick, 100*MiB));
    });

    t.test("growth waits for a calm period", [&](testing & t) {
        auto g = make();
        int64_t now = tick;
        g.update(now, 0);
        int64_t first = -1;
        for (int i = 0; i < 40 && first < 0; ++i) {
            now += tick;
            const int64_t change = g.update(now, (i == 5 ? 900 : 2000)*MiB);
            if (change != 0) {
                first = i;
                t.assert_equal("grows by the least free memory seen", 388*MiB, change);
            }
        }
        t.assert_equal("after 10 seconds", int64_t(20), first);
        t.assert_equal("then at once", 488*MiB, g.update(now + tick, 1000*MiB));
    });

    t.test("a neighbor that comes and goes", [&](testing & t) {
        auto g = make();
        int64_t now = tick;
        g.update(now, 0);
        for (int i = 0; i < 200; ++i) {
            now += tick;
            t.assert_equal("no growth", int64_t(0), g.update(now, (i % 4 < 2 ? 2276 : 512)*MiB));
        }
    });

    t.test("idle time is not calm time", [&](testing & t) {
        auto g = make();
        g.update(tick, 0);
        t.assert_equal("starts the period", int64_t(0), g.update(2*tick, 2000*MiB));
        t.assert_equal("an hour later",     int64_t(0), g.update(3600*int64_t(1000000), 2000*MiB));
    });

    t.test("own allocations do not delay the growth", [&](testing & t) {
        auto g = make();
        g.reclaimed();
        t.assert_equal("shrinks", -262*MiB, g.update(1*tick, 250*MiB));
        t.assert_equal("grows at once", 1488*MiB, g.update(2*tick, 2000*MiB));
    });

    // measured at the first request after the start: the process took 280 MiB more after the first update
    t.test("own allocations in steps", [&](testing & t) {
        auto g = make();
        g.reclaimed();
        t.assert_equal("keeps",         int64_t(0), g.update(1*tick, 512*MiB));
        t.assert_equal("shrinks",       -280*MiB,   g.update(2*tick, 232*MiB));
        t.assert_equal("grows at once", 1488*MiB,   g.update(3*tick, 2000*MiB));
    });

    t.test("an idle time does not end the excuse", [&](testing & t) {
        auto g = make();
        g.update(tick, 512*MiB);
        g.reclaimed();
        const int64_t now = 3600*int64_t(1000000);
        t.assert_equal("keeps",         int64_t(0), g.update(now, 512*MiB));
        t.assert_equal("shrinks",       -280*MiB,   g.update(now + 1*tick, 232*MiB));
        t.assert_equal("grows at once", 1488*MiB,   g.update(now + 2*tick, 2000*MiB));
    });

    t.test("the excuse ends after 3 seconds", [&](testing & t) {
        auto g = make();
        g.reclaimed();
        for (int i = 1; i <= 6; ++i) {
            g.update(i*tick, 512*MiB);
        }
        t.assert_equal("shrinks",       -512*MiB,   g.update(7*tick, 0));
        t.assert_equal("does not grow", int64_t(0), g.update(8*tick, 2000*MiB));
    });
}

// the case measured with a program that took 1.5 GiB: the free memory reads 0 while the process is above its budget
static void test_pressure(testing & t) {
    const groups_t groups = mixed_groups();
    llama_moe_elastic_governor g;
    g.margin     = 512*MiB;
    g.hysteresis = 256*MiB;
    const int64_t other = 3654*MiB; // the memory of the process outside of the slots
    int64_t cache  = bytes_of(groups, llama_moe_elastic_split(groups, 6848*MiB));
    int64_t now    = 0;
    auto run = [&](int64_t budget, int n) {
        for (int i = 0; i < n; ++i) {
            now += 500000;
            const int64_t change = g.update(now, (size_t) std::max<int64_t>(0, budget - other - cache));
            if (change != 0) {
                cache = bytes_of(groups, llama_moe_elastic_split(groups, cache + change));
            }
        }
    };
    run(11014*MiB, 1);
    const int64_t calm = cache;
    run(9478*MiB, 6);
    t.assert_true("fits the budget within 3 seconds", other + cache <= (9478 - 256)*MiB);
    const int64_t shrunk = cache;
    run(11242*MiB, 3);
    t.assert_equal("a short pause does not grow it", shrunk, cache);
    run(11014*MiB, 25);
    t.assert_true("grows back", cache >= calm - 300*MiB);
    const int64_t before = cache;
    run(11014*MiB, 100);
    t.assert_equal("and stays", before, cache);
}

// the memory given back while the cache is lent: granules of 2 MiB, some of them unmapped
static void test_tail(testing & t) {
    const size_t gran = 2*MiB;
    const std::vector<int> map = { 1, 1, 0, 0, 1, 1, 1, 0, 1 };
    const size_t end = map.size()*gran;
    auto mapped = [&](size_t x) {
        size_t res = 0;
        for (size_t i = x/gran; i < map.size(); ++i) {
            res += map[i]*gran;
        }
        return res;
    };
    auto tail = [&](size_t lo, size_t bytes) { return llama_moe_elastic_tail(lo*gran, end, gran, bytes, mapped)/gran; };
    t.assert_equal("nothing asked",             size_t(9), tail(0, 0));
    t.assert_equal("one byte takes a granule",  size_t(8), tail(0, 1));
    t.assert_equal("a whole granule",           size_t(8), tail(0, gran));
    t.assert_equal("holes do not count",        size_t(6), tail(0, gran + 1));
    t.assert_equal("four granules",             size_t(4), tail(0, 4*gran));
    t.assert_equal("across the second hole",    size_t(1), tail(0, 5*gran));
    t.assert_equal("all of it",                 size_t(0), tail(0, 6*gran));
    t.assert_equal("not below the lent part",   size_t(5), tail(5, 6*gran));
    t.assert_equal("everything",                size_t(5), tail(5, SIZE_MAX));
    t.assert_equal("the lent part is all",      size_t(9), tail(9, gran));
}

int main() {
    testing t;
    t.test("split",    test_split);
    t.test("governor", test_governor);
    t.test("pressure", test_pressure);
    t.test("tail",     test_tail);
    return t.summary();
}
