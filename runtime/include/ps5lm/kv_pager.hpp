// kv_pager.hpp — host side of KV paging (docs/KV-PAGING.md): the bookkeeping that needs no GPU, tested on any Linux box.
//
//   PagerSlots    which 4-token block sits in which hot slot of one attention layer, and which slot goes next
//   PagerHost     answers the requests of kv_fill.comp: choose slots, read the blocks, hand them over
//   BlockReader   many small O_DIRECT reads in one io_uring batch, neighbours merged
//   plan_compact  which pages to copy where so that expert slots taken by the elastic KV can go back to the pool
//
// The scheme is HKV's (github.com/ashhart/HKV: 4-token blocks aligned to the indexer, a hot window in memory, the rest on
// the SSD) on top of what this engine already has (elastic KV, session store). Unlike HKV nothing is approximated: a
// token whose selection misses a block waits for that block.
#pragma once

#include <fcntl.h>
#include <liburing.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace ps5lm {

inline constexpr uint32_t kPgNone = 0xFFFFFFFFu;  // map entry: the block is on the drive only (shaders/kv_want.comp)

// Hot slots of one layer. A slot holds one block (4 positions). Recency comes from the GPU: stamp[slot] = the sequence
// number of the last pass that selected it. It is read after that pass ended, so for the pass that is running now the
// caller hands over `used`, a bitmap of the slots it selects.
class PagerSlots {
public:
    void init(uint32_t n_slots, const uint32_t* stamp) {  // slot s starts out holding block s
        stamp_ = stamp;
        block_.resize(n_slots);
        for (uint32_t s = 0; s < n_slots; ++s) block_[s] = s;
        given_.assign(n_slots, 0);
        queue_.clear();
        qhead_ = 0;
    }
    uint32_t size() const { return uint32_t(block_.size()); }
    uint32_t block(uint32_t slot) const { return block_[slot]; }
    // The slot for `block` in pass `seq`: the least recently selected one that this pass neither selects nor was given
    // already. victim = the block it held.
    uint32_t take(uint32_t block, uint32_t seq, const uint32_t* used, uint32_t& victim) {
        for (int round = 0; round < 2; ++round) {
            while (qhead_ < queue_.size()) {
                const Cand c = queue_[qhead_++];
                if (stamp_[c.slot] != c.stamp || !free_for(c.slot, seq, used)) continue;  // selected since it was queued
                victim = block_[c.slot];
                block_[c.slot] = block;
                given_[c.slot] = seq;
                return c.slot;
            }
            refill(seq, used);
        }
        throw std::logic_error("KV pager: every hot slot is in use");
    }

private:
    struct Cand { uint32_t stamp, slot; };
    static constexpr size_t kQueue = 512;
    bool free_for(uint32_t s, uint32_t seq, const uint32_t* used) const { return given_[s] != seq && !((used[s >> 5] >> (s & 31)) & 1u); }
    void refill(uint32_t seq, const uint32_t* used) {
        queue_.clear();
        qhead_ = 0;
        for (uint32_t s = 0; s < size(); ++s)
            if (free_for(s, seq, used)) queue_.push_back({stamp_[s], s});
        const auto older = [](const Cand& a, const Cand& b) { return a.stamp != b.stamp ? a.stamp < b.stamp : a.slot > b.slot; };
        if (queue_.size() > kQueue) {
            std::nth_element(queue_.begin(), queue_.begin() + kQueue, queue_.end(), older);
            queue_.resize(kQueue);
        }
        std::sort(queue_.begin(), queue_.end(), older);
    }
    const uint32_t* stamp_ = nullptr;
    std::vector<uint32_t> block_, given_;
    std::vector<Cand> queue_;
    size_t qhead_ = 0;
};

// Small reads at any offset of an O_DIRECT file: widened to 4 KiB pages, sorted, overlapping or touching ones merged,
// submitted together. Returns only when every byte arrived; throws otherwise.
class BlockReader {
public:
    struct Req { uint64_t off; uint32_t len; uint8_t* dst; };
    BlockReader() {
        if (::posix_memalign(reinterpret_cast<void**>(&buf_), 4096, kBuf) != 0) throw std::bad_alloc();
        ring_ok_ = io_uring_queue_init(kDepth, &ring_, 0) == 0;  // without a ring: plain preads
    }
    ~BlockReader() {
        if (ring_ok_) io_uring_queue_exit(&ring_);
        std::free(buf_);
    }
    BlockReader(const BlockReader&) = delete;
    BlockReader& operator=(const BlockReader&) = delete;

    void read(int fd, std::vector<Req>& rq) {
        std::sort(rq.begin(), rq.end(), [](const Req& a, const Req& b) { return a.off < b.off; });
        size_t i = 0;
        while (i < rq.size()) {
            const size_t first = i;
            uint64_t used = 0;
            ext_.clear();
            at_.clear();
            for (; i < rq.size(); ++i) {
                const uint64_t lo = rq[i].off & ~4095ull, hi = (rq[i].off + rq[i].len + 4095) & ~4095ull;
                if (hi - lo > kBuf) throw std::logic_error("KV pager: request too large");
                const bool join = !ext_.empty() && lo <= ext_.back().off + ext_.back().len && hi - ext_.back().off <= kMaxExt;
                const uint64_t end = join ? ext_.back().off + ext_.back().len : 0, add = join ? (hi > end ? hi - end : 0) : hi - lo;
                if (used + add > kBuf || (!join && ext_.size() == kDepth)) break;
                if (join) ext_.back().len += uint32_t(add); else ext_.push_back({lo, uint32_t(add), used});
                used += add;
                at_.push_back(ext_.back().buf + (rq[i].off - ext_.back().off));
            }
            run(fd);
            for (size_t k = first; k < i; ++k) std::memcpy(rq[k].dst, buf_ + at_[k - first], rq[k].len);
            reads += ext_.size();
            bytes += used;
        }
    }
    uint64_t reads = 0, bytes = 0;

private:
    struct Ext { uint64_t off; uint32_t len; uint64_t buf; };
    static constexpr uint64_t kBuf = 4ull << 20, kMaxExt = 128ull << 10;
    static constexpr unsigned kDepth = 256;
    void rest(int fd, const Ext& e, uint64_t done) {
        while (done < e.len) {
            const ssize_t r = ::pread(fd, buf_ + e.buf + done, e.len - done, off_t(e.off + done));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error(std::string("KV pager: read failed: ") + (r < 0 ? std::strerror(errno) : "short file"));
            done += uint64_t(r);
        }
    }
    void run(int fd) {
        size_t queued = 0;
        if (ring_ok_) {
            for (; queued < ext_.size(); ++queued) {
                io_uring_sqe* s = io_uring_get_sqe(&ring_);
                if (!s) break;
                io_uring_prep_read(s, fd, buf_ + ext_[queued].buf, ext_[queued].len, ext_[queued].off);
                io_uring_sqe_set_data64(s, queued);
            }
            res_.assign(queued, 0);
            for (size_t sub = 0; sub < queued;) {
                const int r = io_uring_submit(&ring_);
                if (r > 0) { sub += size_t(r); continue; }
                if (r == -EINTR || r == -EAGAIN) continue;
                throw std::runtime_error("KV pager: io_uring submit failed");
            }
            for (size_t got = 0; got < queued;) {  // reap everything before anything can throw: buf_ is the target
                io_uring_cqe* c = nullptr;
                const int r = io_uring_wait_cqe(&ring_, &c);
                if (r == -EINTR) continue;
                if (r < 0) throw std::runtime_error("KV pager: io_uring wait failed");
                res_[io_uring_cqe_get_data64(c)] = c->res;
                io_uring_cqe_seen(&ring_, c);
                ++got;
            }
        }
        for (size_t k = 0; k < ext_.size(); ++k) {
            const int64_t r = k < queued ? res_[k] : 0;
            // an error or a short read is retried once more with pread, page by page from where it stopped
            if (r < int64_t(ext_[k].len)) rest(fd, ext_[k], r > 0 ? uint64_t(r) & ~4095ull : 0);
        }
    }
    io_uring ring_{};
    bool ring_ok_ = false;
    uint8_t* buf_ = nullptr;
    std::vector<Ext> ext_;
    std::vector<uint64_t> at_;
    std::vector<int32_t> res_;
};

// The mailbox of kv_fill.comp (word offsets) and the host's half of the exchange. The GPU is waiting inside a command
// buffer when a request shows up, so pump() blocks until the rows are there.
class PagerHost {
public:
    static constexpr uint32_t kReq = 0, kCount = 1, kAck = 2, kUsed = 64, kMiss = 1024, kSlot = 3072, kVictim = 5120, kData = 8192;
    static constexpr uint32_t kMaxMiss = 2048;    // 4 columns x 512 blocks
    static constexpr uint32_t kMaxSlots = 16384;  // the used bitmap
    static constexpr uint32_t kMinSlots = kMaxMiss + 1024;
    using FileOff = std::function<uint64_t(uint32_t layer, bool v, uint32_t block)>;
    // hdr word 2: how long kv_fill waits, 2 s in shader clock ticks (ns_per_tick = timestampPeriod: 10 on the PS5, 1 on lavapipe)
    static uint32_t wait_ticks(float ns_per_tick) { return uint32_t(std::min(4e9, 2e9 / std::max(0.5, double(ns_per_tick)))); }
    static uint64_t box_bytes(uint32_t kb, uint32_t vb) { return kData * 4ull + uint64_t(kMaxMiss) * (kb + vb); }

    // kb / vb = bytes per block of the K / V cache; stamps = layers x slots words
    void init(void* box, uint32_t layers, uint32_t slots, const uint32_t* stamps, uint32_t kb, uint32_t vb, FileOff off) {
        if (slots < kMinSlots || slots > kMaxSlots) throw std::runtime_error("KV pager: hot slots out of range");
        box_ = static_cast<uint8_t*>(box);
        kb_ = kb; vb_ = vb;
        off_ = std::move(off);
        ly_.resize(layers);
        for (uint32_t a = 0; a < layers; ++a) ly_[a].init(slots, stamps + uint64_t(a) * slots);
        data_.resize(uint64_t(kMaxMiss) * (kb + vb));
        done_ = 0;
    }
    PagerSlots& layer(uint32_t a) { return ly_[a]; }
    // Pass `seq` is running: answer its request if there is a new one. Returns the number of blocks brought in.
    uint32_t pump(int fd, uint32_t seq) {
        const uint32_t id = *word(kReq);
        if (id == done_ || id / 16 != seq) return 0;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        uint32_t n = 0;
        std::memcpy(&n, box_ + kCount * 4, 4);
        const uint32_t a = id % 16;
        if (!n || n > kMaxMiss || a >= ly_.size()) throw std::runtime_error("KV pager: bad request");
        // the mailbox is GPU-uncached memory: whole-array copies only
        std::memcpy(used_, box_ + kUsed * 4, sizeof used_);
        std::memcpy(miss_, box_ + kMiss * 4, n * 4);
        rq_.clear();
        const uint32_t bw = kb_ + vb_;
        for (uint32_t i = 0; i < n; ++i) {
            slot_[i] = ly_[a].take(miss_[i], seq, used_, victim_[i]);
            rq_.push_back({off_(a, false, miss_[i]), kb_, data_.data() + uint64_t(i) * bw});
            rq_.push_back({off_(a, true, miss_[i]), vb_, data_.data() + uint64_t(i) * bw + kb_});
        }
        rd_.read(fd, rq_);
        std::memcpy(box_ + kSlot * 4, slot_, n * 4);
        std::memcpy(box_ + kVictim * 4, victim_, n * 4);
        std::memcpy(box_ + kData * 4, data_.data(), uint64_t(n) * bw);
        __atomic_thread_fence(__ATOMIC_SEQ_CST);  // drains the write-combining buffers too (mfence / locked op)
        *word(kAck) = id;
        done_ = id;
        ++requests;
        blocks += n;
        return n;
    }
    const BlockReader& reader() const { return rd_; }
    uint64_t requests = 0, blocks = 0;

private:
    volatile uint32_t* word(uint32_t w) { return reinterpret_cast<volatile uint32_t*>(box_ + uint64_t(w) * 4); }
    uint8_t* box_ = nullptr;
    uint32_t kb_ = 0, vb_ = 0, done_ = 0;
    FileOff off_;
    std::vector<PagerSlots> ly_;
    BlockReader rd_;
    std::vector<BlockReader::Req> rq_;
    std::vector<uint8_t> data_;
    uint32_t used_[kMaxSlots / 32], miss_[kMaxMiss], slot_[kMaxMiss], victim_[kMaxMiss];
};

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
