// Elastic KV: which pages to move so that retired expert slots can return to the pool (FlashEngine::ek_compact).
// Host-only and free of Vulkan; tested by runtime/tests/test_kv_pager.cpp. runtime and runtime-glm hold the same file.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace ps5lm {

// Expert slots retired for the KV can only return from the low end of the retired range upwards (ek_retire_one takes them
// from the end of each size class downwards). Pages are named by their offset in the slab.
struct CompactClass {
    uint32_t begin = 0, end = 0;  // slots of the class
    uint32_t rb = 0;              // first retired slot
};
struct CompactPlan {
    std::vector<uint32_t> rb;                          // new first retired slot per class
    std::vector<std::pair<uint32_t, uint32_t>> moves;  // (index into live, index into free): copy live page -> free page
    std::vector<uint32_t> keep_free;                   // free pages that stay free (inside still-retired slots)
};
// slot_off[s] = slab offset of slot s; live / free = pages the KV uses / holds unused, all inside retired slots.
inline CompactPlan plan_compact(const std::vector<CompactClass>& cls, const std::vector<uint64_t>& slot_off, const std::vector<uint64_t>& live,
                                const std::vector<uint64_t>& free) {
    CompactPlan p;
    const size_t nc = cls.size();
    std::vector<std::vector<uint64_t>> pg(nc);  // pages per class, ascending
    const auto cls_of = [&](uint64_t g) {
        size_t c = nc - 1;
        while (c > 0 && g < slot_off[cls[c].begin]) --c;
        return c;
    };
    for (uint64_t g : live) pg[cls_of(g)].push_back(g);
    for (uint64_t g : free) pg[cls_of(g)].push_back(g);
    std::vector<size_t> drop(nc, 0);
    for (size_t c = 0; c < nc; ++c) { std::sort(pg[c].begin(), pg[c].end()); p.rb.push_back(cls[c].rb); }
    size_t kept = live.size() + free.size();
    const auto frac = [&](size_t c) { return double(cls[c].end - p.rb[c]) / double(std::max(1u, cls[c].end - cls[c].begin)); };
    std::vector<bool> stuck(nc, false);
    for (;;) {
        size_t best = nc;
        for (size_t c = 0; c < nc; ++c)
            if (!stuck[c] && p.rb[c] < cls[c].end && (best == nc || frac(c) > frac(best))) best = c;
        if (best == nc) break;
        // giving back slot rb: every page that starts below the next slot goes with it
        size_t d = drop[best];
        const bool last = p.rb[best] + 1 == cls[best].end;
        while (d < pg[best].size() && (last || pg[best][d] < slot_off[p.rb[best] + 1])) ++d;
        if (kept - (d - drop[best]) < live.size()) { stuck[best] = true; continue; }
        kept -= d - drop[best];
        drop[best] = d;
        ++p.rb[best];
    }
    const auto stays = [&](uint64_t g) {
        const size_t c = cls_of(g);
        return p.rb[c] < cls[c].end && g >= slot_off[p.rb[c]];
    };
    for (uint32_t i = 0; i < free.size(); ++i) if (stays(free[i])) p.keep_free.push_back(i);
    for (uint32_t i = 0; i < live.size(); ++i)
        if (!stays(live[i])) { p.moves.push_back({i, p.keep_free.back()}); p.keep_free.pop_back(); }
    return p;
}

}  // namespace ps5lm
