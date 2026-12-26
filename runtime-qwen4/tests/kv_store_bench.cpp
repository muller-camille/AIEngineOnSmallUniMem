// kv_store_bench DIR [ctx=262144] [window=65536]: cold-block load and session restore times of the KV pager on the
// drive that holds DIR (host memory stands in for the GPU buffers). Run it twice for an A/B:
//   QWEN4_KV_IO=serial ./kv_store_bench DIR     one buffered pread per block, as before
//   ./kv_store_bench DIR                        batched, coalesced, O_DIRECT
// Needs about 2 x ctx x 6 KiB of disk. Stop the engine first.
#include "ps5lm/qwen4_kv_store.hpp"

#include <random>

using namespace ps5lm::qwen4;
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static void drop_cache(const std::string& f) {
    const int fd = ::open(f.c_str(), O_RDONLY);
    if (fd < 0) return;
    ::fdatasync(fd);
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: kv_store_bench DIR [ctx] [window]\n"); return 2; }
    const std::string dir = std::string(argv[1]) + "/kv_store_bench";
    const uint32_t ctx = argc > 2 ? uint32_t(std::atoi(argv[2])) & ~255u : 262144u;
    const uint32_t win = argc > 3 ? uint32_t(std::atoi(argv[3])) & ~1023u : 65536u;
    if (ctx <= win || win < 4096u) { std::fprintf(stderr, "need ctx > window >= 4096\n"); return 2; }
    const uint64_t pb = 528;
    ::mkdir(dir.c_str(), 0755);
    std::vector<uint32_t> map(ctx / 4), toks(ctx, 1);
    std::vector<uint8_t> qsa(10ull * win * pb, 1), mtp(win * pb, 1);
    KvSpillPager pg;
    pg.init(dir + "/spill.bin", ctx, win, 11, pb, map.data(), qsa.data(), mtp.data());
    auto t = Clock::now();
    for (uint32_t p = 0; p < ctx; p += 256) pg.ensure_write_range(p, 256);
    std::printf("fill %u tokens (window %u): %.0f ms\n", ctx, win, ms_since(t));

    std::mt19937 rng(1);
    for (uint32_t miss : {22u, 128u, 512u}) {
        std::vector<double> lat;
        for (int it = 0; it < 40; ++it) {
            std::vector<uint32_t> sel{0}, blks;
            while (blks.size() < miss) {
                const uint32_t b = rng() % (ctx / 4);
                if (pg.blk_to_slot[b] < 0 && std::find(blks.begin(), blks.end(), b) == blks.end()) blks.push_back(b);
            }
            std::sort(blks.begin(), blks.end());
            for (uint32_t b : blks) for (uint32_t j = 0; j < 4; ++j) sel.push_back(b * 4 + j);
            sel[0] = uint32_t(sel.size() - 1);
            drop_cache(pg.path);
            t = Clock::now();
            const uint32_t *list = sel.data(), base = 0, at = ctx - 1;
            pg.ensure_selected_tokens_batch(&list, &base, &at, 1);
            lat.push_back(ms_since(t));
        }
        std::sort(lat.begin(), lat.end());
        std::printf("load %3u cold blocks: median %.2f ms, p90 %.2f ms\n", miss, lat[20], lat[36]);
    }
    {
        Q4SessionStore ss;
        ss.open(dir + "/store", "bench", 1e6);
        Q4SessionStore::Eng e;
        e.pg = &pg;
        int id = -1;
        if (!ss.save(e, id, toks)) { std::fprintf(stderr, "save failed\n"); return 1; }
        const std::string kv = ss.ss[size_t(id)].dir + "/kv.bin";
        for (uint32_t n : {win, ctx}) {
            pg.reset();
            drop_cache(kv);
            t = Clock::now();
            pg.adopt_file(ss.bound >= 0 ? pg.io.open_file(kv, O_RDONLY, 0) : -1, n / 4);
            std::printf("restore %u tokens: %.0f ms\n", n, ms_since(t));
        }
        Q4SessionStore::remove_dir(ss.ss[size_t(id)].dir);
    }
    pg.close();
    ::rmdir((dir + "/store").c_str());
    ::rmdir(dir.c_str());
    return 0;
}
