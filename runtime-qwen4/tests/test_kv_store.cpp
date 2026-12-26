// KV spill pager + session store on plain host memory (no GPU): every block the pager maps must hold exactly the bytes
// that were written for it, whatever was evicted, reloaded, saved or restored in between.
#include "ps5lm/qwen4_kv_store.hpp"

#include <memory>
#include <random>

using namespace ps5lm::qwen4;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { ++failures; std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); } } while (0)

namespace {
constexpr uint32_t LAYERS = 11, MAX_CTX = 32768;
constexpr uint64_t POS_BYTES = 528, BLK_BYTES = 4 * POS_BYTES;

struct Rig {
    uint32_t res_ctx;
    std::vector<uint32_t> map;
    std::vector<uint8_t> qsa, mtp, pk, rk, gdn;
    KvSpillPager pg;
    std::vector<uint32_t> gen = std::vector<uint32_t>(MAX_CTX / 4, 0);  // version last written to each block

    Rig(const std::string& dir, uint32_t res)
        : res_ctx(res), map(MAX_CTX / 4), qsa(10ull * res * POS_BYTES), mtp(res * POS_BYTES),
          pk(uint64_t(LAYERS) * (MAX_CTX / 4) * 132), rk(uint64_t(LAYERS) * 1024 * 256), gdn(5000) {
        pg.init(dir + "/spill.bin", MAX_CTX, res, LAYERS, POS_BYTES, map.data(), qsa.data(), mtp.data());
    }
    uint8_t* at(uint32_t l, uint32_t slot) {
        return l < 10 ? qsa.data() + uint64_t(l) * res_ctx * POS_BYTES + slot * BLK_BYTES : mtp.data() + slot * BLK_BYTES;
    }
    static uint64_t word(uint32_t b, uint32_t l, uint32_t g, uint64_t i) {
        return (uint64_t(b) << 40) ^ (uint64_t(l) << 32) ^ (uint64_t(g) << 48) ^ (i * 0x9E3779B97F4A7C15ull);
    }
    void fill(uint32_t b, uint32_t g) {
        gen[b] = g;
        for (uint32_t l = 0; l < LAYERS; ++l) {
            auto* w = reinterpret_cast<uint64_t*>(at(l, map[b]));
            for (uint64_t i = 0; i < BLK_BYTES / 8; ++i) w[i] = word(b, l, g, i);
            std::memset(pk.data() + (uint64_t(l) * (MAX_CTX / 4) + b) * 132, int(b * 7 + l + g), 132);
        }
    }
    bool holds(uint32_t b) {
        if (map[b] >= res_ctx / 4 || pg.blk_to_slot[b] != int32_t(map[b])) return false;
        for (uint32_t l = 0; l < LAYERS; ++l) {
            const auto* w = reinterpret_cast<const uint64_t*>(at(l, map[b]));
            for (uint64_t i = 0; i < BLK_BYTES / 8; ++i) if (w[i] != word(b, l, gen[b], i)) return false;
        }
        return true;
    }
    void write(uint32_t p0, uint32_t n, uint32_t g = 1) {
        pg.ensure_write_range(p0, n);
        for (uint32_t b = p0 / 4; b <= (p0 + n - 1) / 4; ++b) fill(b, g);
    }
    void prefill(uint32_t n) { for (uint32_t p = 0; p < n; p += 256) write(p, std::min(256u, n - p)); }
    void select(const std::vector<uint32_t>& blks, uint32_t pos) {
        std::vector<uint32_t> sel{0};
        for (uint32_t b : blks) for (uint32_t j = 0; j < 4; ++j) sel.push_back(b * 4 + j);
        sel[0] = uint32_t(sel.size() - 1);
        const uint32_t *list = sel.data(), base = 0;
        pg.ensure_selected_tokens_batch(&list, &base, &pos, 1);
    }
    // Every mapped block is correct, and the maps agree with each other.
    bool consistent() {
        uint32_t cold = 0;
        for (uint32_t b = 0; b < MAX_CTX / 4; ++b) {
            if (map[b] != 0xFFFFFFFFu) { if (pg.slot_to_blk[map[b]] != int32_t(b) || !holds(b)) return false; }
            else if (pg.blk_to_slot[b] != -1) return false;
            else if (pg.blk_flushed[b]) ++cold;
        }
        return cold == pg.n_evicted_live && pg.io.idle();
    }
    Q4SessionStore::Eng eng() {
        Q4SessionStore::Eng e;
        e.pg = &pg; e.idx_pk = pk.data(); e.idx_pk_layer_stride = uint64_t(MAX_CTX / 4) * 132; e.idx_rk = rk.data();
        e.n_qsa_layers = LAYERS; e.gdn_S = gdn.data(); e.gdn_S_sz = gdn.size();
        return e;
    }
};

std::vector<uint32_t> pick(std::mt19937& rng, uint32_t n_blk, uint32_t k) {
    std::vector<uint32_t> v;
    for (uint32_t i = 0; i < k; ++i) v.push_back(rng() % n_blk);
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}
}  // namespace

static void evict_and_reload(const std::string& dir) {
    Rig r(dir, 4096);
    r.prefill(20000);
    CHECK(r.pg.has_spilled());
    CHECK(r.consistent());
    std::mt19937 rng(1);
    uint32_t pos = 20000;
    for (int step = 0; step < 200; ++step) {
        auto want = pick(rng, pos / 4, 1 + rng() % 512);
        r.select(want, pos);
        for (uint32_t b : want) CHECK(r.holds(b));
        r.write(pos & ~3u, 4, 2 + uint32_t(step));       // decode appends (and dirties) blocks between selections
        if (step % 10 == 0) r.write((rng() % 4000) * 4, 64, 1000 + uint32_t(step));  // rewrite an old, maybe cold range
        pos += 4;
    }
    CHECK(r.consistent());
    std::vector<uint32_t> bmp(MAX_CTX / 128);
    auto want = pick(rng, pos / 4, 700);
    for (uint32_t b : want) bmp[b / 32] |= 1u << (b % 32);
    r.pg.bitmap_union_load_slot(0, bmp.data(), uint32_t(bmp.size()), pos & ~3u, 4);
    for (uint32_t b : want) CHECK(r.holds(b));
    CHECK(r.consistent());
}

static void adjacent_blocks_are_merged(const std::string& dir) {
    Rig r(dir, 4096);
    r.prefill(20000);
    std::vector<uint32_t> run;
    for (uint32_t b = 100; b < 164; ++b) run.push_back(b);
    const uint64_t ops0 = r.pg.io.stat_read_ops, loads0 = r.pg.stat_loads;
    r.select(run, 20000);
    CHECK(r.pg.stat_loads - loads0 == 64);
    if (r.pg.io.using_uring()) CHECK(r.pg.io.stat_read_ops - ops0 == 2);
    for (uint32_t b : run) CHECK(r.holds(b));
}

// Below, at and beyond the RAM window. Beyond it, restore used to fail and the conversation was prefilled again.
static void restore_any_size(const std::string& dir) {
    for (uint32_t n : {3001u, 4096u, 4100u, 20002u, 32768u}) {
        Q4SessionStore ss;
        ss.open(dir + "/store" + std::to_string(n), "fp", 16.0);
        std::vector<uint32_t> toks(n);
        for (uint32_t i = 0; i < n; ++i) toks[i] = i * 3 + 1;
        int id = -1;
        std::vector<uint32_t> gen;
        std::vector<uint8_t> pk, gdn;
        {
            Rig a(dir, 4096);
            a.prefill(n);
            for (size_t i = 0; i < a.gdn.size(); ++i) a.gdn[i] = uint8_t(i * 31 + n);
            CHECK(ss.save(a.eng(), id, toks));
            gen = a.gen; pk = a.pk; gdn = a.gdn;
        }
        Rig b(dir, 4096);
        b.prefill(9000);  // another conversation's data must not survive in RAM or in spill.bin
        for (auto& g : b.gen) g = 0;
        b.pg.reset();
        CHECK(ss.restore(b.eng(), id, n) == n);
        b.gen = gen;
        CHECK(b.consistent());
        CHECK(b.gdn == gdn);
        for (uint32_t l = 0; l < LAYERS; ++l)
            CHECK(std::memcmp(b.pk.data() + uint64_t(l) * (MAX_CTX / 4) * 132, pk.data() + uint64_t(l) * (MAX_CTX / 4) * 132, uint64_t(n / 4) * 132) == 0);
        CHECK(b.holds((n - 1) / 4));  // the newest block is resident
        std::mt19937 rng(n);
        for (int i = 0; i < 40; ++i) {
            auto want = pick(rng, n / 4, 400);
            b.select(want, n - 1);
            for (uint32_t x : want) CHECK(b.holds(x));
        }
        if (n + 512 <= MAX_CTX) {  // continue the conversation, save it again, restore again
            b.write(n & ~3u, 512 + (n & 3u), 5);
            for (uint32_t i = 0; i < 512; ++i) toks.push_back(i);
            CHECK(ss.save(b.eng(), id, toks));
            gen = b.gen;
            b.pg.reset();
            CHECK(ss.restore(b.eng(), id, uint32_t(toks.size())) == toks.size());
            b.gen = gen;
            CHECK(b.consistent());
        }
    }
}

static void damaged_session_is_refused(const std::string& dir) {
    Q4SessionStore ss;
    ss.open(dir + "/damaged", "fp", 16.0);
    std::vector<uint32_t> toks(20000, 7);
    int id = -1;
    Rig r(dir, 4096);
    r.prefill(20000);
    CHECK(ss.save(r.eng(), id, toks));
    CHECK(::truncate((ss.ss[size_t(id)].dir + "/kv.bin").c_str(), off_t(r.pg.disk_stride * 4000)) == 0);
    r.pg.reset();
    CHECK(ss.restore(r.eng(), id, 20000) == 0);
    CHECK(!r.pg.has_spilled());
    CHECK(ss.ss.empty());  // a later save must not add to it
    r.prefill(20000);  // the pager is usable afterwards
    CHECK(r.consistent());
}

// A save that replaces the end of a conversation and dies halfway: what is on the drive must not claim the old tokens.
static void interrupted_save_is_consistent(const std::string& dir) {
    std::vector<uint32_t> x(12000, 7), y(12000, 7);
    for (size_t i = 6000; i < y.size(); ++i) y[i] = 9;
    Rig r(dir, 16384);
    int id = -1;
    {
        Q4SessionStore ss;
        ss.open(dir + "/cut", "fp", 16.0);
        std::vector<uint32_t> head(x.begin(), x.begin() + 4096);
        r.write(0, 4096);
        CHECK(ss.save(r.eng(), id, head));
        r.write(4096, 12000 - 4096);
        CHECK(ss.save(r.eng(), id, x));
        r.write(6000, 6000, 2);
        CHECK(::mkdir((ss.ss[size_t(id)].dir + "/rs.12000.tmp").c_str(), 0755) == 0);  // the save stops after the KV blocks
        CHECK(!ss.save(r.eng(), id, y));
    }
    Q4SessionStore ss;  // the next start
    ss.open(dir + "/cut", "fp", 16.0);
    CHECK(ss.ss.size() == 1);
    CHECK(ss.best(x, x.size()).pos == 4096);
    ::unlink((ss.ss[0].dir + "/rs.4096").c_str());  // a checkpoint without its file is not offered
    Q4SessionStore s2;
    s2.open(dir + "/cut", "fp", 16.0);
    CHECK(s2.best(x, x.size()).pos == 0);
}

static void read_error_leaves_no_garbage_mapped(const std::string& dir) {
    Rig r(dir, 4096);
    r.prefill(20000);
    const int good = ::dup(r.pg.fd), wronly = ::open(r.pg.path.c_str(), O_WRONLY);
    CHECK(::dup2(wronly, r.pg.fd) == r.pg.fd);  // reads now fail, write-backs still work
    bool threw = false;
    try { r.select({10, 11, 499, 600, 601, 900}, 20000); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    CHECK(r.consistent());
    CHECK(!r.holds(10));
    CHECK(::dup2(good, r.pg.fd) == r.pg.fd);
    ::close(good);
    ::close(wronly);
    r.select({10, 11, 499, 600, 601, 900}, 20000);
    for (uint32_t b : {10u, 11u, 499u, 600u, 601u, 900u}) CHECK(r.holds(b));
}

static void write_error_forgets_the_copy(const std::string& dir) {
    Rig r(dir, 4096);
    r.prefill(20000);
    const int good = ::dup(r.pg.fd), rdonly = ::open(r.pg.path.c_str(), O_RDONLY);
    CHECK(::dup2(rdonly, r.pg.fd) == r.pg.fd);
    bool threw = false;
    try { r.select({10, 11, 499}, 20000); } catch (const std::exception&) { threw = true; }
    CHECK(threw);
    CHECK(r.consistent());
    CHECK(::dup2(good, r.pg.fd) == r.pg.fd);
    ::close(good);
    ::close(rdonly);
    r.select({10, 11, 499}, 20000);
    CHECK(r.holds(10) && r.holds(11) && r.holds(499));
    CHECK(r.consistent());
}

int main() {
    char tmpl[] = "kvtest.XXXXXX";  // in the build directory: /tmp is often tmpfs, which would not exercise O_DIRECT
    const std::string dir = ::mkdtemp(tmpl);
    evict_and_reload(dir);
    adjacent_blocks_are_merged(dir);
    restore_any_size(dir);
    damaged_session_is_refused(dir);
    interrupted_save_is_consistent(dir);
    read_error_leaves_no_garbage_mapped(dir);
    write_error_forgets_the_copy(dir);
    (void)!std::system(("rm -rf ./" + dir).c_str());
    if (failures) { std::fprintf(stderr, "%d failure(s)\n", failures); return 1; }
    std::puts("test_kv_store: all passed");
    return 0;
}
