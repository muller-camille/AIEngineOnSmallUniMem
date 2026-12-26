// kv_want.comp + kv_fill.comp + PagerHost against a reference, on any Vulkan 1.3 device (lavapipe is enough): after the
// two passes every entry of every selection list must name a cache row holding the bytes of the position it named before.
// argv[1] = shader directory. Exit 77 (skipped) without a suitable device.
#include "ps5lm/kv_pager.hpp"
#include "ps5lm/vk.hpp"

#include <memory>
#include <random>
#include <set>

using namespace ps5lm;

struct alignas(8) PcWant { uint64_t hdr, sel, map, stamp, work; uint32_t sstr, pad; };
struct alignas(8) PcFill { uint64_t hdr, sel, map, stamp, work, box, err, kc, vc; uint32_t sstr, T, layer, kw, vw, pad; };
static uint32_t word_at(uint32_t layer, bool v, uint32_t pos, uint32_t j) {  // what row `pos` holds
    uint32_t x = (pos * 131u + j) * 2654435761u ^ (layer * 7919u + (v ? 0x5bd1e995u : 0u));
    return x ^ (x >> 15);
}

int main(int argc, char** argv) {
    const std::string sd = argc > 1 ? argv[1] : "shaders";
    std::unique_ptr<vk::Ctx> cp;
    try { cp = std::make_unique<vk::Ctx>(); } catch (const std::exception& e) { std::printf("skipped: %s\n", e.what()); return 77; }
    vk::Ctx& c = *cp;
    if (!c.has_clock) { std::puts("skipped: no shader clock"); return 77; }
    const uint32_t LY = 2, N = 40960, HOT = PagerHost::kMinSlots * 4, SEL = 2064, KW = 66, VW = 72, CUT = 32768;  // V rows of another size than K
    auto kc = std::vector<vk::Buffer>(LY), vc = std::vector<vk::Buffer>(LY);
    char path[] = "kv_pager_gpu_XXXXXX";
    const int w = ::mkstemp(path);
    if (w < 0) return 1;
    const uint64_t kspan = uint64_t(CUT) * KW * 4, vspan = uint64_t(CUT) * VW * 4;
    for (uint32_t a = 0; a < LY; ++a) {
        kc[a] = c.create(uint64_t(N) * KW * 4);
        vc[a] = c.create(uint64_t(N) * VW * 4);
        auto *k = kc[a].as<uint32_t>(), *v = vc[a].as<uint32_t>();
        for (uint32_t p = 0; p < N; ++p) {
            for (uint32_t j = 0; j < KW; ++j) k[uint64_t(p) * KW + j] = word_at(a, false, p, j);
            for (uint32_t j = 0; j < VW; ++j) v[uint64_t(p) * VW + j] = word_at(a, true, p, j);
        }
        if (::pwrite(w, k, kspan, off_t(a * (kspan + vspan))) != ssize_t(kspan) || ::pwrite(w, v, vspan, off_t(a * (kspan + vspan) + kspan)) != ssize_t(vspan)) return 1;
        std::memset(k + uint64_t(HOT) * KW, 0xEE, uint64_t(CUT - HOT) * KW * 4);  // what paging would have unmapped
        std::memset(v + uint64_t(HOT) * VW, 0xEE, uint64_t(CUT - HOT) * VW * 4);
    }
    ::fsync(w);
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd < 0) fd = ::open(path, O_RDONLY);
    ::unlink(path);

    auto hdr = c.create(4096), sel = c.create(uint64_t(4) * SEL * 4), map = c.create(uint64_t(LY) * (N / 4) * 4), stamp = c.create(uint64_t(LY) * (HOT / 4) * 4);
    auto work = c.create(16384), box = c.create(PagerHost::box_bytes(KW * 16, VW * 16));
    for (auto* b : {&hdr, &stamp, &work, &box}) std::memset(b->map, 0, b->size);
    hdr.as<uint32_t>()[2] = PagerHost::wait_ticks(c.props.limits.timestampPeriod);
    for (uint32_t a = 0; a < LY; ++a)
        for (uint32_t b = 0; b < N / 4; ++b) map.as<uint32_t>()[a * (N / 4) + b] = b < HOT / 4 ? b : kPgNone;
    PagerHost ph;
    ph.init(box.map, LY, HOT / 4, stamp.as<uint32_t>(), KW * 16, VW * 16,
            [&](uint32_t a, bool v, uint32_t b) { return a * (kspan + vspan) + (v ? kspan : 0) + uint64_t(b) * (v ? VW : KW) * 16; });
    auto pw = c.pipeline(sd + "/kv_want.spv", sizeof(PcWant), 0), pf = c.pipeline(sd + "/kv_fill.spv", sizeof(PcFill), 0);
    const VkFence f = c.fence();
    std::mt19937 rng(7);
    uint64_t checked = 0, moved = 0;
    for (uint32_t seq = 1; seq <= 120; ++seq) {
        const uint32_t a = seq % LY, T = 1 + rng() % 4;
        const bool off = seq == 60;  // paging switched off: the lists must stay as they are
        hdr.as<uint32_t>()[0] = off ? 0 : CUT;
        hdr.as<uint32_t>()[1] = seq;
        std::vector<std::vector<uint32_t>> want(T);
        for (uint32_t t = 0; t < T; ++t) {
            std::set<uint32_t> bl;
            // mostly a moving neighbourhood, some strays; now and then a pass with nothing in common (every block misses)
            const uint32_t base = (seq / 10 * 700 + t * 40) % (N / 4 - 900);
            while (bl.size() < 512) bl.insert(seq % 25 == 0 || rng() % 10 == 0 ? rng() % (N / 4) : base + rng() % 800);
            auto& l = want[t];
            for (uint32_t b : bl) for (uint32_t j = 0; j < 4; ++j) l.push_back(4 * b + j);
            for (uint32_t j = 0; j < rng() % 4; ++j) l.push_back(N - 4 + j);
            uint32_t* s = sel.as<uint32_t>() + uint64_t(t) * SEL;
            s[0] = uint32_t(l.size());
            std::memcpy(s + 1, l.data(), l.size() * 4);
        }
        const auto cb = c.cmd();
        vk::Ctx::begin(cb);
        PcWant q{hdr.addr, sel.addr, map.addr + uint64_t(a) * N, stamp.addr + uint64_t(a) * HOT, work.addr, SEL * 4, 0};
        vk::Ctx::dispatch(cb, pw, &q, T);
        vk::Ctx::barrier(cb);
        PcFill g{hdr.addr, sel.addr, q.map, q.stamp, work.addr, box.addr, hdr.addr + 64, kc[a].addr, vc[a].addr, SEL * 4, T, a, KW * 4, VW * 4, 0};
        vk::Ctx::dispatch(cb, pf, &g, 1);
        vk::Ctx::barrier(cb);
        vk::Ctx::end(cb);
        c.submit(cb, f);
        while (vkGetFenceStatus(c.dev, f) == VK_NOT_READY) moved += ph.pump(fd, seq);
        vkResetFences(c.dev, 1, &f);
        vkFreeCommandBuffers(c.dev, c.pool, 1, &cb);
        if (hdr.as<uint32_t>()[16]) { std::fprintf(stderr, "FAIL pass %u: control error %u\n", seq, hdr.as<uint32_t>()[16]); return 1; }
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t* s = sel.as<uint32_t>() + uint64_t(t) * SEL;
            for (size_t i = 0; i < want[t].size(); ++i) {
                const uint32_t p = want[t][i], r = s[1 + i];
                if (off || p >= CUT) { if (r != p) { std::fprintf(stderr, "FAIL pass %u: position %u moved to %u\n", seq, p, r); return 1; } continue; }
                bool same = r < HOT;
                for (uint32_t j = 0; j < KW && same; ++j) same = kc[a].as<uint32_t>()[uint64_t(r) * KW + j] == word_at(a, false, p, j);
                for (uint32_t j = 0; j < VW && same; ++j) same = vc[a].as<uint32_t>()[uint64_t(r) * VW + j] == word_at(a, true, p, j);
                if (!same) { std::fprintf(stderr, "FAIL pass %u column %u: row %u does not hold position %u\n", seq, t, r, p); return 1; }
                ++checked;
            }
        }
    }
    // the GPU's map and the host's slot table agree
    for (uint32_t a = 0; a < LY; ++a) {
        uint32_t mapped = 0;
        for (uint32_t b = 0; b < CUT / 4; ++b) {
            const uint32_t s = map.as<uint32_t>()[a * (N / 4) + b];
            if (s == kPgNone) continue;
            ++mapped;
            if (s >= HOT / 4 || ph.layer(a).block(s) != b) { std::fprintf(stderr, "FAIL map: layer %u block %u -> %u\n", a, b, s); return 1; }
        }
        if (mapped != HOT / 4) { std::fprintf(stderr, "FAIL map: %u blocks mapped, %u slots\n", mapped, HOT / 4); return 1; }
    }
    vkDestroyFence(c.dev, f, nullptr);
    c.destroy(pw); c.destroy(pf);
    for (auto* b : {&hdr, &sel, &map, &stamp, &work, &box}) c.destroy(*b);
    for (uint32_t a = 0; a < LY; ++a) { c.destroy(kc[a]); c.destroy(vc[a]); }
    ::close(fd);
    std::printf("kv_pager_gpu: OK on %s (%llu list entries checked, %llu blocks read in %llu requests)\n", c.props.deviceName, (unsigned long long)checked,
                (unsigned long long)moved, (unsigned long long)ph.requests);
    return moved ? 0 : 1;
}
