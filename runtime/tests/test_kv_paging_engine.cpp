// KV paging inside the engine, on any Vulkan 1.3 device with sparse buffers (lavapipe is enough), without a model: the
// real elastic KV, page compaction, slot return, command recording and re-expansion of FlashEngine, over a small expert
// pool built here. argv[1] = shader directory. Exit 77 = skipped.
#include "ps5lm/flash_engine.hpp"

#include <random>
#include <set>

namespace ps5lm::flash {
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

struct KvPagingTest {
    static constexpr uint32_t CTX = 65536, POS = 60000, SB0 = 102400, SB1 = 126976;  // small slots: a class keeps at least kClassFloor of them
    FlashEngine e;
    std::string file = "kv_paging_rows.bin";
    std::byte* slab = nullptr;
    uint64_t slab_bytes = 0, rows = 0;
    vk::Buffer sel;
    std::mt19937 rng{5};
    uint64_t entries = 0;

    static EngineOptions opt(const std::string& sd) {
        EngineOptions o;
        o.shader_dir = sd;
        o.layers = 8;  // attention layers 3 and 7
        o.max_ctx = CTX;
        o.kv_base = 8192;
        o.kvq = 2;
        o.kv16 = 0;
        o.kv_page = 12288;
        o.persist = true;
        o.kv_page_min = 50000;
        return o;
    }
    explicit KvPagingTest(const std::string& sd) : e(opt(sd), FlashEngine::NoModel{}) {}

    static uint32_t pat(uint64_t w) { const uint32_t x = uint32_t(w) * 2654435761u ^ uint32_t(w >> 32); return x ^ (x >> 13); }

    void build() {
        e.idx_on_ = true;
        e.ek_page_ = 65536;  // the console's sparse page (lavapipe would do 4 KiB)
        e.W_.resize(L + 1);
        e.kc_.assign(L + 1, 0);
        e.vc_.assign(L + 1, 0);
        for (uint32_t l : {3u, 7u, L}) {
            e.W_[l].attn = true;
            e.kc_[l] = e.kv_alloc(2 * e.kv_row(false));
            e.vc_[l] = e.kv_alloc(2 * e.kv_row(true));
            e.kv_alloc(64);
        }
        // two size classes in three chunks, 2 MiB aligned with a gap at the end, like map_pool()
        StreamerConfig cfg;
        cfg.pack_path = file + ".pack";
        cfg.layers = L + 1;
        cfg.slot_bytes = SB1;
        cfg.iopoll = false;
        cfg.sqpoll_cpu = -1;
        cfg.policy = Policy::LFU;
        cfg.layer_class.assign(L + 1, 0);
        for (uint32_t l = 0; l < L; l += 2) cfg.layer_class[l] = 1;
        const std::pair<uint32_t, uint64_t> ch[3] = {{1000, SB0}, {1100, SB0}, {2000, SB1}};
        for (auto [k, b] : ch) {
            for (uint32_t j = 0; j < k; ++j) { cfg.slot_off.push_back(slab_bytes + j * b); cfg.slot_chunk.push_back(uint16_t(cfg.chunks.size())); }
            cfg.chunks.push_back({slab_bytes, 4096});  // only its start matters here; a real length would need RLIMIT_MEMLOCK
            const uint64_t len = (k * b + (2u << 20) - 1) & ~((2ull << 20) - 1);
            e.sch_.push_back(e.ctx_.create(len));
            slab_bytes += len;
        }
        cfg.n_class0 = 2100;
        std::ofstream(cfg.pack_path) << "x";
        slab = static_cast<std::byte*>(::mmap(nullptr, slab_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        CHECK(slab != MAP_FAILED);
        e.st_ = std::make_unique<ExpertStreamer>(cfg, slab, slab_bytes);
        ::unlink(cfg.pack_path.c_str());
        e.ex_off_ = cfg.slot_off;
        e.ex_chunk_ = cfg.slot_chunk;
        for (auto& c : cfg.chunks) e.ex_chunk_start_.push_back(c.first);
        e.n_slots_ = e.n_slots_live_ = uint32_t(cfg.slot_off.size());
        e.slot_bytes_ = cfg.slot_bytes;
        e.ek_init_pool();
        CHECK(e.ek_grow_ok_);
        e.cb_reset_ = e.ctx_.cmd();
        vk::Ctx::begin(e.cb_reset_, false);
        vk::Ctx::end(e.cb_reset_);
        e.ctl_ = e.ctx_.create(FlashEngine::kCtlBytes);
        e.ctlp_ = static_cast<uint8_t*>(e.ctl_.map);
        std::memset(e.ctlp_, 0, FlashEngine::kCtlBytes);
        e.act_stride_ = 16384;
        sel = e.ctx_.create(4 * e.act_stride_);
        // the constructor's order: kvp_init() before record() makes stage_
        CHECK(e.persist_fits() && !e.persist_ok());
        const char* no = e.kvp_refusal();
        if (no) std::fprintf(stderr, "refused: %s\n", no);
        CHECK(!no);
        e.kvp_init();  // stops at the missing uncached memory on lavapipe
        e.stage_ = e.ctx_.create(FlashEngine::kSeg);
        CHECK(e.persist_ok());
        if (!e.kvp_cfg_) e.kvp_setup(e.ctx_.create(e.kvp_box_bytes()));
        e.fence_ = e.fence_ ? e.fence_ : e.ctx_.fence();
        e.tok_cb_[0] = e.cb_reset_;  // "one command buffer per token is available"
        // the conversation's file
        rows = CTX;
        std::vector<uint32_t> w(size_t(rows * e.kv_row_bytes() / 4));
        for (size_t i = 0; i < w.size(); ++i) w[i] = pat(i);
        const int fd = ::open(file.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        CHECK(fd >= 0);
        FlashEngine::io_full(fd, true, reinterpret_cast<uint8_t*>(w.data()), w.size() * 4, 0);
        ::fsync(fd);
        ::close(fd);
    }
    void load(uint32_t pos) {
        const int fd = ::open(file.c_str(), O_RDONLY | O_DIRECT);
        CHECK(fd >= 0);
        e.kv_io(fd, false, 0, (pos + 255) / 256 * 256);
        ::close(fd);
        std::vector<int64_t> t(pos);
        for (uint32_t i = 0; i < pos; ++i) t[i] = i % 1000;
        e.adopt(t, t);
    }
    // what the caches hold in rows [lo, hi) = the file
    void rows_ok(uint64_t lo, uint64_t hi) {
        const std::string out = file + ".out";
        const int fd = ::open(out.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
        CHECK(fd >= 0);
        e.kv_io(fd, true, lo, hi);
        std::vector<uint32_t> w;
        for (size_t i = 0; i < e.kvb_.size(); ++i)
            for (uint64_t r = lo; r < hi; r += 256) {
                const uint64_t off = e.kv_file_off(i, r), len = 256 * e.kvb_[i].per_pos;
                uint8_t* b = e.bounce();
                FlashEngine::io_full(fd, false, b, len, off);
                w.resize(len / 4);
                std::memcpy(w.data(), b, len);
                for (size_t k = 0; k < w.size(); ++k)
                    if (w[k] != pat(off / 4 + k)) { std::fprintf(stderr, "FAIL: cache %zu row %llu word %zu differs\n", i, (unsigned long long)r, k); std::exit(1); }
            }
        ::close(fd);
        ::unlink(out.c_str());
    }
    // every page is used once and lies in a retired slot; live slots are then overwritten as an expert read would do
    uint32_t pool_ok() {
        auto& cc = e.st_->cache();
        std::set<std::pair<VkDeviceMemory, uint64_t>> seen;
        uint32_t retired = 0;
        for (uint32_t s = 0; s < e.n_slots_; ++s) retired += cc.retired(s);
        CHECK(retired == e.ek_retired_ && e.n_slots_live_ == e.n_slots_ - retired);
        const auto page = [&](const std::pair<VkDeviceMemory, uint64_t>& x) {
            CHECK(seen.insert(x).second);
            size_t c = 0;
            while (c < e.sch_.size() && e.sch_[c].mem != x.first) ++c;
            CHECK(c < e.sch_.size() && x.second + e.ek_page_ <= e.sch_[c].size);
            const uint64_t g = e.ex_chunk_start_[c] + x.second;
            const uint32_t len = c == 2 ? SB1 : SB0;
            for (uint32_t s = 0; s < e.n_slots_; ++s)
                if (!cc.retired(s)) CHECK(g + e.ek_page_ <= e.ex_off_[s] || g >= e.ex_off_[s] + len);
        };
        for (auto& b : e.ek_) for (auto& x : b.ext) if (x.first) page(x);
        for (auto& x : e.ek_free_) page(x);
        for (uint32_t s = 0; s < e.n_slots_; ++s) {
            if (cc.retired(s)) continue;
            auto& ch = e.sch_[e.ex_chunk_[s]];
            std::memset(static_cast<uint8_t*>(ch.map) + e.ex_off_[s] - e.ex_chunk_start_[e.ex_chunk_[s]], 0xAB, e.ex_chunk_[s] == 2 ? SB1 : SB0);
        }
        return retired;
    }
    // decode-like passes through the kernels the engine records: every listed row must hold the bytes of its position
    void passes(int n) {
        const uint32_t T = 3;
        auto back = e.ctx_.create(uint64_t(T) * 2052 * 264);
        for (int it = 0; it < n; ++it)
            for (uint32_t l : {3u, 7u}) {
                std::vector<uint32_t> want[T];
                for (uint32_t t = 0; t < T; ++t) {
                    std::set<uint32_t> bl;
                    const uint32_t base = 3000 + 200 * uint32_t(it);
                    while (bl.size() < 512) bl.insert(rng() % 4 ? base + rng() % 1500 : rng() % (POS / 4));
                    for (uint32_t b : bl) for (uint32_t j = 0; j < 4; ++j) want[t].push_back(4 * b + j);
                    auto* s = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sel.map) + t * e.act_stride_);
                    s[0] = 2048;
                    std::memcpy(s + 1, want[t].data(), 2048 * 4);
                }
                auto cb = e.ctx_.cmd();
                vk::Ctx::begin(cb);
                e.KVPAGE(cb, l, sel.addr, T);
                vk::Ctx::end(cb);
                e.kvp_next_pass();
                e.ctx_.submit(cb, e.fence_);
                if (!it && l == 3) ::usleep(400000);  // a slow drive: well inside the 2 s limit, whatever the clock's unit
                while (vkGetFenceStatus(e.ctx_.dev, e.fence_) == VK_NOT_READY) e.service();
                vkResetFences(e.ctx_.dev, 1, &e.fence_);
                CHECK(*e.ctlw(FlashEngine::kCtlErr) == 0);
                size_t ci = 0;
                while (e.kvb_[ci].addr != e.kc_[l]) ++ci;
                std::vector<VkBufferCopy> rg;  // K and V rows have the same size
                for (uint32_t t = 0; t < T; ++t)
                    for (uint32_t i = 0; i < 2048; ++i) {
                        const uint32_t r = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(sel.map) + t * e.act_stride_)[1 + i];
                        CHECK(want[t][i] >= e.kvp_cut_ ? r == want[t][i] : r < e.o_.kv_page);
                        const uint64_t d = (uint64_t(t) * 2048 + i) * 264;
                        rg.push_back({r * 264ull, d, 264});
                    }
                for (int v = 0; v < 2; ++v) {
                    vk::Ctx::begin(cb);
                    FlashEngine::xbar(cb);
                    vkCmdCopyBuffer(cb, e.kvb_[ci + size_t(v)].sparse, back.buf, uint32_t(rg.size()), rg.data());
                    FlashEngine::xbar(cb);
                    vk::Ctx::end(cb);
                    e.ctx_.run(cb);
                    for (uint32_t t = 0; t < T; ++t)
                        for (uint32_t i = 0; i < 2048; ++i) {
                            const uint64_t w = e.kv_file_off(ci + size_t(v), want[t][i]) / 4;
                            const uint32_t* g = back.as<uint32_t>() + (uint64_t(t) * 2048 + i) * 66;
                            for (uint32_t k = 0; k < 66; ++k) CHECK(g[k] == pat(w + k));
                            ++entries;
                        }
                }
                vkFreeCommandBuffers(e.ctx_.dev, e.ctx_.pool, 1, &cb);
            }
        e.ctx_.destroy(back);
    }
    void enter() {
        CHECK(!e.kvp_wanted(10) && e.kvp_wanted(256));
        const uint64_t before = e.ek_retired_;
        CHECK(e.kvp_enter(file, rows));
        CHECK(e.kvp_on() && e.kvp_cut_ == (POS - 4096) / 256 * 256);
        CHECK(pool_ok() < before);
    }
    // A long prefill: its rows sit in pages between those of the growing KV. Afterwards only what the KV needs stays retired.
    void prefill_rows_go_back() {
        load(20000);
        const uint32_t before = pool_ok();
        VkDeviceSize al = 0;
        uint32_t bits = 0;
        const uint64_t part = 30ull << 20;
        e.cek_.b = e.ctx_.create_sparse(2 * part, al, bits);
        CHECK(e.ek_page_ % al == 0);
        e.ek_grow_buf(e.cek_, part);
        e.n_slots_live_ = e.n_slots_ - uint32_t(e.ek_retired_);
        e.ek_ensure(26000);                                   // the KV grows from below the chunk's pages
        e.ek_grow_buf(e.cek_, 2 * part);
        e.n_slots_live_ = e.n_slots_ - uint32_t(e.ek_retired_);
        const uint32_t during = pool_ok();
        CHECK(during > before + 2 * part / SB1);
        e.carry_release();
        CHECK(pool_ok() == during);                           // still held: the next chunk would take them again
        e.ek_settle();
        const uint32_t after = pool_ok();
        rows_ok(0, 20224);
        load(20000);
        e.ek_ensure(26000);
        CHECK(after <= pool_ok() + 4);                        // as if the prefill had never needed them
        e.ek_settle();
        rows_ok(0, 20224);
        e.reset();
        CHECK(pool_ok() == 0);
        // a growth that cannot be served leaves an engine that serves the next request
        bool refused = false;
        try { e.ek_grow_buf(e.cek_, 1ull << 40); } catch (const RequestError&) { refused = true; }
        CHECK(refused && e.ek_retired_ > 0);
        e.reset();
        CHECK(pool_ok() == 0 && e.ek_free_.empty());
    }
    int run() {
        build();
        prefill_rows_go_back();
        load(POS);
        pool_ok();
        rows_ok(0, 60160);
        CHECK(!e.kvp_enter(file, 20000));                     // too little on the drive
        CHECK(!e.kvp_enter(file + ".missing", rows));
        enter();
        passes(6);
        rows_ok(55904 / 256 * 256, 60160);                    // a save of the new rows leaves paging on
        CHECK(e.kvp_on());
        e.ek_ensure(64000);                                   // the context grows while paged
        pool_ok();
        passes(2);
        e.kvp_exit(CTX);                                      // a long prefill follows
        pool_ok();
        rows_ok(0, 60160);
        enter();                                              // again, now with moved pages
        passes(3);
        rows_ok(0, 60160);                                    // saving under another conversation reads all rows back
        CHECK(!e.kvp_on());
        enter();
        passes(2);
        load(POS);                                            // another conversation is read over it
        CHECK(!e.kvp_on());
        pool_ok();
        rows_ok(0, 60160);
        enter();
        passes(2);
        e.kvp_exit(20000);                                    // back to a snapshot at 20,000
        pool_ok();
        CHECK(e.kv_tokens().size() >= 20000);
        rows_ok(0, e.ek_commit_);
        load(POS);
        enter();
        passes(1);
        e.reset();
        CHECK(pool_ok() == 0 && e.ek_free_.empty() && e.ek_commit_ == 8192 && e.kv_tokens().size() == 8192);
        rows_ok(0, 8192);
        load(POS);                                            // and the pool still grows after all that
        pool_ok();
        rows_ok(0, 60160);
        ::unlink(file.c_str());
        std::printf("kv_paging_engine: OK on %s (page %llu KiB, %llu rows checked in %llu waits, %llu blocks read)\n", e.ctx_.props.deviceName,
                    (unsigned long long)(e.ek_page_ >> 10), (unsigned long long)entries, (unsigned long long)e.stats_.kvp_req, (unsigned long long)e.stats_.kvp_blocks);
        return e.stats_.kvp_blocks ? 0 : 1;
    }
};
}  // namespace ps5lm::flash

int main(int argc, char** argv) {
    try {
        ps5lm::vk::Ctx c;
        if (!c.has_sparse || !c.has_clock) { std::puts("skipped: no sparse buffers or shader clock"); return 77; }
    } catch (const std::exception& ex) { std::printf("skipped: %s\n", ex.what()); return 77; }
    try {
        ps5lm::flash::KvPagingTest t(argc > 1 ? argv[1] : "shaders");
        return t.run();
    } catch (const std::exception& ex) { std::fprintf(stderr, "FAIL: %s\n", ex.what()); return 1; }
}
