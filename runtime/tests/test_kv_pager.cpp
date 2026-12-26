// Host half of KV paging: slot choice, batched reads, page compaction. No GPU.
#include "ps5lm/kv_pager.hpp"

#include <cstdio>
#include <map>
#include <random>
#include <set>

using namespace ps5lm;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static int slots() {
    std::mt19937 rng(1);
    const uint32_t S = 256, B = 4096;
    std::vector<uint32_t> stamp(S, 0);
    PagerSlots p;
    p.init(S, stamp.data());
    std::map<uint32_t, uint32_t> where;
    for (uint32_t s = 0; s < S; ++s) where[s] = s;
    for (uint32_t seq = 1; seq < 3000; ++seq) {
        std::set<uint32_t> want;
        const uint32_t base = (seq / 40 * 97) % (B - 200);  // a slowly moving neighbourhood + strays
        while (want.size() < 100) want.insert(rng() % 5 ? base + rng() % 180 : rng() % B);
        std::vector<uint32_t> used(S / 32, 0), hit, miss;
        for (uint32_t b : want) {
            auto it = where.find(b);
            if (it == where.end()) { miss.push_back(b); continue; }
            used[it->second >> 5] |= 1u << (it->second & 31);
            hit.push_back(it->second);
        }
        // the slot evicted must be the oldest one that is free for this pass
        std::set<uint32_t> given;
        for (uint32_t b : miss) {
            uint32_t oldest = ~0u, v = ~0u;
            for (uint32_t s = 0; s < S; ++s)
                if (!((used[s >> 5] >> (s & 31)) & 1) && !given.count(s)) oldest = std::min(oldest, stamp[s]);
            const uint32_t s = p.take(b, seq, used.data(), v);
            CHECK(!((used[s >> 5] >> (s & 31)) & 1) && given.insert(s).second);
            CHECK(stamp[s] == oldest);
            CHECK(where.at(v) == s);
            where.erase(v);
            where[b] = s;
            CHECK(p.block(s) == b);
        }
        for (uint32_t s : hit) stamp[s] = seq;
        for (uint32_t s : given) stamp[s] = seq;
    }
    std::vector<uint32_t> all(S / 32, ~0u);
    uint32_t v;
    try { p.take(1, 9999, all.data(), v); CHECK(!"must throw"); } catch (const std::logic_error&) {}
    return 0;
}

static int reads() {
    char path[] = "kv_pager_XXXXXX";
    const int w = ::mkstemp(path);
    CHECK(w >= 0);
    std::vector<uint8_t> f(24u << 20);
    std::mt19937 rng(2);
    for (size_t i = 0; i + 4 <= f.size(); i += 4) { const uint32_t x = rng(); std::memcpy(&f[i], &x, 4); }
    CHECK(::write(w, f.data(), f.size()) == ssize_t(f.size()));
    ::fsync(w);
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) fd = ::open(path, O_RDONLY);  // tmpfs
    ::unlink(path);
    CHECK(fd >= 0);
    BlockReader rd;
    for (uint32_t n : {1u, 7u, 72u, 1000u, 4096u}) {
        std::vector<uint8_t> out(size_t(n) * 1056);
        std::vector<BlockReader::Req> rq;
        std::vector<uint64_t> off(n);
        for (uint32_t i = 0; i < n; ++i) {
            off[i] = n == 1000 ? 4096 + i * 1056ull : rng() % (f.size() / 1056) * 1056ull;  // 1000: one contiguous run
            rq.push_back({off[i], 1056, &out[size_t(i) * 1056]});
        }
        const uint64_t r0 = rd.reads;
        rd.read(fd, rq);
        for (uint32_t i = 0; i < n; ++i) CHECK(!std::memcmp(&out[size_t(i) * 1056], &f[off[i]], 1056));
        if (n == 1000) CHECK(rd.reads - r0 <= 10);  // neighbours are merged
    }
    std::vector<uint8_t> o(1056);
    std::vector<BlockReader::Req> bad{{f.size() + 8192, 1056, o.data()}};
    try { rd.read(fd, bad); CHECK(!"must throw"); } catch (const std::runtime_error&) {}
    std::vector<BlockReader::Req> good{{f.size() - 1056, 1056, o.data()}};  // still usable; the last bytes of the file
    rd.read(fd, good);
    CHECK(!std::memcmp(o.data(), &f[f.size() - 1056], 1056));
    ::close(fd);
    return 0;
}

static int compact() {
    std::mt19937 rng(3);
    for (int it = 0; it < 400; ++it) {
        // two classes, slots of different sizes laid out over chunks with a gap at the end, pages chunk-aligned
        const uint64_t PG = 65536;
        std::vector<CompactClass> cls(it % 5 ? 2 : 1);
        std::vector<uint64_t> off, chunk_end;
        uint64_t g = 0;
        for (auto& c : cls) {
            const uint64_t sz = (40 + rng() % 500) * 4096;
            c.begin = uint32_t(off.size());
            for (uint32_t ch = 0, nch = 1 + rng() % 3; ch < nch; ++ch) {
                const uint32_t k = 5 + rng() % 30;
                for (uint32_t j = 0; j < k; ++j) off.push_back(g + j * sz);
                g += (k * sz + (2u << 20) - 1) & ~((2ull << 20) - 1);  // next chunk
                chunk_end.push_back(g);
            }
            c.end = uint32_t(off.size());
            c.rb = c.begin + (c.end - c.begin) / 4 + rng() % ((c.end - c.begin) * 3 / 4 + 1);
        }
        std::vector<uint64_t> live, fre;
        for (size_t c = 0; c < cls.size(); ++c) {
            if (cls[c].rb == cls[c].end) continue;
            const uint64_t lo = off[cls[c].rb], hi = c + 1 < cls.size() ? off[cls[c + 1].begin] : g;
            for (uint64_t q = (lo + PG - 1) / PG * PG; q + PG <= hi; q += PG) (rng() % 100 < uint32_t(it % 101) ? live : fre).push_back(q);
        }
        const CompactPlan p = plan_compact(cls, off, live, fre);
        std::set<uint64_t> now;
        std::vector<bool> moved(live.size(), false), taken(fre.size(), false);
        for (auto [a, b] : p.moves) {
            CHECK(!moved[a] && !taken[b]);
            moved[a] = taken[b] = true;
            CHECK(now.insert(fre[b]).second);
        }
        for (size_t i = 0; i < live.size(); ++i) if (!moved[i]) CHECK(now.insert(live[i]).second);
        for (uint32_t i : p.keep_free) { CHECK(!taken[i]); CHECK(now.insert(fre[i]).second); }
        uint32_t dropped_max = 0;
        for (size_t c = 0; c < cls.size(); ++c) {
            CHECK(p.rb[c] >= cls[c].rb && p.rb[c] <= cls[c].end);
            if (p.rb[c] < cls[c].end) dropped_max = std::max<uint32_t>(dropped_max, uint32_t((off[cls[c].begin + 1] - off[cls[c].begin]) / PG) + 1 + 32);  // + the gap that ends a chunk
        }
        // no page in use or kept lies in a slot that went back
        for (uint64_t q : now) {
            const size_t c = cls.size() == 2 && q >= off[cls[1].begin] ? 1 : 0;
            CHECK(p.rb[c] < cls[c].end && q >= off[p.rb[c]]);
        }
        CHECK(p.keep_free.size() <= dropped_max);  // what is left over is less than one more slot
        if (live.empty()) for (size_t c = 0; c < cls.size(); ++c) CHECK(p.rb[c] == cls[c].end);
    }
    return 0;
}

int main() {
    if (slots() || reads() || compact()) return 1;
    std::puts("kv_pager: OK");
    return 0;
}
