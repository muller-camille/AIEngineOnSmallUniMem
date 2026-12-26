#pragma once
// kv_block_io.hpp -- batched record I/O for the KV spill pager.
//
// The pager used to issue one buffered pread per missing block, so a step that missed n blocks paid n round trips to
// the drive in series, and the page cache kept copies of KV on a machine that has none to spare. Here the misses of one
// guard call are sorted, adjacent blocks are merged into one read, and everything goes to the drive at once with
// O_DIRECT. The scheme (block-aligned records, coalesced parallel reads that bypass the page cache, resume by mapping
// the stored file instead of loading it) follows HorizonKV's L4 store (https://github.com/ashhart/HKV, MIT);
// this is an independent implementation on io_uring.
//
// QWEN4_KV_IO=serial falls back to one buffered pread/pwrite at a time (for an A/B, or a kernel without io_uring).
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <liburing.h>
#include <new>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

namespace ps5lm::qwen4 {

class AlignedBuf {
public:
    AlignedBuf() = default;
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    ~AlignedBuf() { std::free(p_); }
    void resize(size_t n) {
        std::free(p_);
        p_ = nullptr;
        n_ = (n + 4095u) & ~size_t(4095u);
        void* p = nullptr;
        if (::posix_memalign(&p, 4096, n_) != 0) throw std::bad_alloc();
        p_ = static_cast<uint8_t*>(p);
        std::memset(p_, 0, n_);
    }
    uint8_t* data() { return p_; }
    size_t size() const { return n_; }

private:
    uint8_t* p_ = nullptr;
    size_t n_ = 0;
};

class KvBlockIo {
public:
    static constexpr uint32_t BATCH = 256;    // records per staging buffer (6 MiB at 24 KiB)
    static constexpr uint32_t MAX_RUN = 32;   // records merged into one request

    bool direct = false;
    uint64_t stat_read_ops = 0, stat_write_ops = 0;

    KvBlockIo() = default;
    KvBlockIo(const KvBlockIo&) = delete;
    KvBlockIo& operator=(const KvBlockIo&) = delete;
    ~KvBlockIo() { drop_ring(); }

    void init(uint64_t stride) {
        discard();
        stride_ = stride;
        rbuf_.resize(BATCH * stride);
        wbuf_.resize(BATCH * stride);
        const char* m = std::getenv("QWEN4_KV_IO");
        serial_ = m && std::string(m) == "serial";
        if (!serial_ && !ring_up_) ring_up_ = io_uring_queue_init(BATCH, &ring_, 0) == 0;
    }
    bool using_uring() const { return ring_up_ && !serial_; }

    // O_DIRECT when the filesystem takes it, else buffered.
    int open_file(const std::string& path, int flags, mode_t mode) {
        if (!serial_ && stride_ % 4096u == 0) {
            const int fd = ::open(path.c_str(), flags | O_DIRECT, mode);
            if (fd >= 0) { direct = true; return fd; }
        }
        direct = false;
        return ::open(path.c_str(), flags, mode);
    }

    bool idle() const { return rq_.empty() && wq_.empty(); }
    void discard() { rq_.clear(); wq_.clear(); }

    bool writes_full() const { return wq_.size() >= BATCH; }
    // Returns the staging record to fill. Call write_queued() first when writes_full().
    uint8_t* queue_write(uint32_t blk) {
        wq_.push_back(blk);
        return wbuf_.data() + (wq_.size() - 1u) * stride_;
    }
    void write_queued(int fd) {
        if (wq_.empty()) return;
        ops_.clear();
        for (uint32_t i = 0; i < wq_.size(); ++i) add_op(wbuf_.data(), i, wq_[i]);
        stat_write_ops += ops_.size();
        run(fd, true);
        wq_.clear();
    }

    void queue_read(uint32_t blk, uint32_t slot) { rq_.push_back({blk, slot}); }
    // Reads every queued record and hands it to sink(blk, slot, record). On an exception, the records not yet handed
    // over are still queued (for_each_pending_read).
    template <class Sink>
    void read_queued(int fd, Sink&& sink) {
        std::sort(rq_.begin(), rq_.end(), [](const Req& a, const Req& b) { return a.blk > b.blk; });  // served from the back
        while (!rq_.empty()) {
            const uint32_t n = uint32_t(std::min<size_t>(BATCH, rq_.size()));
            const Req* last = rq_.data() + rq_.size() - 1u;
            ops_.clear();
            for (uint32_t i = 0; i < n; ++i) add_op(rbuf_.data(), i, (last - i)->blk);
            stat_read_ops += ops_.size();
            run(fd, false);
            for (uint32_t i = 0; i < n; ++i) sink((last - i)->blk, (last - i)->slot, rbuf_.data() + uint64_t(i) * stride_);
            rq_.resize(rq_.size() - n);
        }
    }
    template <class F>
    void for_each_pending_read(F&& f) const { for (const Req& r : rq_) f(r.blk, r.slot); }
    template <class F>
    void for_each_pending_write(F&& f) const { for (uint32_t b : wq_) f(b); }

    // Copy records [0, n) from src to dst at the same offsets without passing through user space where possible.
    void clone_range(int src, int dst, uint32_t n) {
        const uint64_t len = uint64_t(n) * stride_;
        uint64_t done = 0;
        while (done < len) {
            off_t so = off_t(done), d = off_t(done);
            const ssize_t c = ::copy_file_range(src, &so, dst, &d, size_t(std::min<uint64_t>(len - done, 1ull << 30)), 0);
            if (c < 0 && errno == EINTR) continue;
            if (c <= 0) break;
            done += uint64_t(c);
        }
        for (uint32_t b = uint32_t(done / stride_); b < n;) {  // not supported here: copy through the read buffer
            const uint32_t cnt = std::min(BATCH, n - b);
            ops_.clear();
            for (uint32_t i = 0; i < cnt; ++i) add_op(rbuf_.data(), i, b + i);
            const std::vector<Op> ops = ops_;
            run(src, false);
            ops_ = ops;
            run(dst, true);
            b += cnt;
        }
    }

private:
    struct Req { uint32_t blk, slot; };
    struct Op { uint8_t* p; uint64_t len, off; };

    uint64_t stride_ = 0;
    AlignedBuf rbuf_, wbuf_;
    std::vector<Req> rq_;
    std::vector<uint32_t> wq_;
    std::vector<Op> ops_;
    io_uring ring_{};
    bool ring_up_ = false, serial_ = false;

    void drop_ring() {
        if (ring_up_) io_uring_queue_exit(&ring_);
        ring_up_ = false;
    }

    // Record i of a staging buffer <-> block blk; extends the previous request when both sides are contiguous.
    void add_op(uint8_t* buf, uint32_t i, uint32_t blk) {
        const uint64_t off = uint64_t(blk) * stride_;
        if (!serial_ && !ops_.empty()) {
            Op& o = ops_.back();
            if (o.off + o.len == off && o.len < MAX_RUN * stride_) { o.len += stride_; return; }
        }
        ops_.push_back({buf + uint64_t(i) * stride_, stride_, off});
    }

    static void finish_op(int fd, bool wr, Op o) {
        while (o.len > 0) {
            const ssize_t r = wr ? ::pwrite(fd, o.p, o.len, off_t(o.off)) : ::pread(fd, o.p, o.len, off_t(o.off));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error(std::string("KV block ") + (wr ? "write" : "read") + " failed: " +
                                                 (r < 0 ? std::strerror(errno) : "end of file"));
            o.p += r; o.len -= uint64_t(r); o.off += uint64_t(r);
        }
    }

    // Issue ops_ (at most BATCH) and wait for all of them. A short or failed request is finished synchronously, which
    // also turns a real error into an exception. Never returns with a request still in flight.
    void run(int fd, bool wr) {
        if (!using_uring() || ops_.size() == 1u) {
            for (const Op& o : ops_) finish_op(fd, wr, o);
            return;
        }
        const uint32_t n = uint32_t(ops_.size());
        for (uint32_t i = 0; i < n; ++i) {
            io_uring_sqe* q = io_uring_get_sqe(&ring_);  // the ring holds BATCH entries and is empty here
            if (wr) io_uring_prep_write(q, fd, ops_[i].p, unsigned(ops_[i].len), ops_[i].off);
            else    io_uring_prep_read(q, fd, ops_[i].p, unsigned(ops_[i].len), ops_[i].off);
            io_uring_sqe_set_data64(q, i);
        }
        uint32_t submitted = 0, done = 0;
        bool broken = false;
        while (done < (broken ? submitted : n)) {
            if (!broken && submitted < n) {
                const int r = io_uring_submit(&ring_);
                if (r > 0) submitted += uint32_t(r);
                else if (r != -EINTR && r != -EAGAIN && r != -EBUSY) { broken = true; continue; }
                if (submitted == done) continue;
            }
            io_uring_cqe* c = nullptr;
            const int w = io_uring_wait_cqe(&ring_, &c);
            if (w == -EINTR || w == -EAGAIN) continue;
            if (w < 0) std::abort();  // requests in flight into our buffers and no way to wait for them
            do {
                Op& o = ops_[size_t(io_uring_cqe_get_data64(c))];
                if (c->res > 0) { o.p += c->res; o.len -= uint64_t(c->res); o.off += uint64_t(c->res); }
                io_uring_cqe_seen(&ring_, c);
                ++done;
            } while (io_uring_peek_cqe(&ring_, &c) == 0);
        }
        if (broken) drop_ring();  // queued but unsubmitted requests die with the ring; serial from now on
        for (const Op& o : ops_) if (o.len > 0) finish_op(fd, wr, o);
    }
};

}  // namespace ps5lm::qwen4
