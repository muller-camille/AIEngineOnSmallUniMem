// Decode and prefill past the RAM window: does every attention layer see every block it selected? Runs the engine's own step(),
// verify_batch(), mtp_step(), prefill_chunk(), batch_step() and prefill_slot() on any Vulkan 1.3 device (lavapipe is
// enough) with a generated empty model and stand-in kernels (tests/standin) that count rows they cannot see. argv: directory of the real .spv files (for the names),
// directory of the stand-ins. Exit 77 = skipped.
#include "ps5lm/qwen4_flash.hpp"

#include <filesystem>
#include <random>

using namespace ps5lm;
using namespace ps5lm::qwen4;
namespace fs = std::filesystem;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

static void write_st(const fs::path& p, const std::string& json, const std::vector<uint8_t>& head, uint64_t payload) {
    std::ofstream f(p, std::ios::binary);
    const uint64_t n = json.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << json;
    f.write(reinterpret_cast<const char*>(head.data()), std::streamsize(head.size()));
    f.close();
    fs::resize_file(p, 8 + n + payload);  // the rest is a hole
}
static std::string ent(const std::string& k, uint64_t a, uint64_t b, const char* shape = "[1]") {
    return "\"" + k + "\":{\"dtype\":\"U8\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(a) + "," + std::to_string(b) + "]},";
}

// Every tensor is a 4 KiB hole, except q_norm / k_norm: the stand-in's counters and layer number.
static void make_model(const fs::path& d) {
    std::string j = "{" + ent("model.language_model.embed_tokens.trellis", 4096, 8192) + ent("model.language_model.embed_tokens.signs", 0, 4096);
    write_st(d / "t_embed.safetensors", j + "}", {}, 4096 + 2000 * 1552);
    const std::string np = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
    j = "{" + ent(np + "layer_multipliers", 0, 24) + ent(np + "head_vocab_sizes", 32, 160) + ent(np + "head_offsets", 160, 288) + ent(np + "head_bias", 288, 4384);
    for (int s = 0; s < 128; ++s) j += ent(np + "shard_" + std::to_string(s) + ".trellis", 8192, 16384);
    std::vector<uint8_t> h(160);
    for (int i = 0; i < 3; ++i) reinterpret_cast<uint64_t*>(h.data())[i] = 2 * i + 3;
    for (int i = 0; i < 16; ++i) reinterpret_cast<uint64_t*>(h.data() + 32)[i] = 997;
    write_st(d / "ngram_embedding.safetensors", j + "}", h, 8192 + 1000 * 130);

    j = "{";
    std::vector<uint8_t> t(4096 * 32);
    uint32_t nq = 0;
    auto z = [&](const std::string& k) { j += ent(k, 0, 4096); };
    auto lin = [&](const std::string& k) { z(k + ".suh"); z(k + ".svh"); j += ent(k + ".trellis", 0, 4096, "[128,128,48]"); };
    auto hc = [&](const std::string& k) { for (const char* s : {".hc_norm.weight", ".input_mix_weight_down.weight", ".input_mix_weight_up.weight", ".block_inject_weight.weight"}) z(k + s); };
    auto layer = [&](const std::string& l, bool qsa) {
        hc(l + ".attn_hyper_connection");
        hc(l + ".mlp_hyper_connection");
        if (qsa) {
            for (const char* s : {".q_proj", ".k_proj", ".v_proj", ".o_proj", ".indexer.index_qk_proj"}) lin(l + ".self_attn" + s);
            z(l + ".self_attn.indexer.q_layernorm.weight");
            z(l + ".self_attn.indexer.k_layernorm.weight");
            ++nq;
            j += ent(l + ".self_attn.q_norm.weight", 4096 * (1 + nq), 4096 * (2 + nq));
            j += ent(l + ".self_attn.k_norm.weight", 4096 * (16 + nq), 4096 * (17 + nq));
            std::memcpy(t.data() + 4096 * (16 + nq), &nq, 4);
        } else {
            for (const char* s : {".in_proj_qkv", ".in_proj_z", ".out_proj"}) lin(l + ".linear_attn" + s);
            for (const char* s : {".conv1d.weight", ".in_proj_a.weight", ".in_proj_b.weight", ".A_log", ".dt_bias", ".norm.weight"}) z(l + ".linear_attn" + s);
        }
        z(l + ".mlp.gate.weight");
        z(l + ".mlp.shared_expert_gate.weight");
        for (const char* s : {".gate_proj", ".up_proj", ".down_proj"}) lin(l + ".mlp.shared_expert" + s);
    };
    for (const char* s : {".key_proj", ".value_proj", ".norm_key", ".norm_query", ".norm_conv", ".conv1d"}) z(std::string("model.language_model.layers.1.ple") + s + ".weight");
    for (int l = 0; l < 40; ++l) layer("model.language_model.layers." + std::to_string(l), l % 4 == 3);
    layer("mtp.layers.0", true);
    hc("model.language_model.hyper_connection_mixer");
    hc("mtp.hyper_connection_mixer");
    for (const char* s : {"lm_head", "mtp.fc_embedding", "mtp.fc_hidden"}) lin(s);
    z("mtp.pre_fc_norm_embedding.weight");
    z("mtp.pre_fc_norm_hidden.weight");
    write_st(d / "t_trunk.safetensors", j + "}", t, t.size());

    std::ofstream x(d / "t.txt");
    for (int l = 0; l < 41; ++l) x << l << " 4 16 " << l * 4096 << " 4096\n";
    std::ofstream(d / "t.pack").close();
    fs::resize_file(d / "t.pack", 41 * 4096);
}

struct Run {
    Qwen4FlashEngine e;
    std::mt19937 rng{7};
    bool ok = true;
    explicit Run(const EngineOpts& o) : e(o) {}
    uint32_t tok() { return rng() % 1000; }
    uint32_t* st(uint32_t q) { return static_cast<uint32_t*>(e.trunk_buf.map) + 1024 * (2 + q); }  // q = 0..9 trunk, 10 MTP
    void mtp_rows(uint32_t p0, uint32_t p1) { for (uint32_t p = p0; p < p1; ++p) e.mtp_step(tok(), p, true, false); }
    void report(const char* what, uint32_t at = 0, uint32_t nq = 11) {  // at = 4: prefill counters
        uint64_t rows = 0, cold = 0, wrong = 0, lost = 0;
        uint32_t bad = 0;
        for (uint32_t q = 0; q < nq; ++q) {
            const uint32_t* s = st(q);
            CHECK(s[at] > 0);
            rows += s[at]; cold += s[at + 1]; wrong += s[at + 2]; lost += s[3];
            bad += s[at + 1] || s[at + 2] || s[3];
        }
        const uint64_t loads = e.kv_spill.stat_loads;
        std::printf("  %-28s %9llu rows selected, %8llu not in memory (%.1f%%), %llu wrong, %llu not written, %u of %u layers affected, %llu blocks loaded\n", what,
                    (unsigned long long)rows, (unsigned long long)cold, 100.0 * double(cold) / double(rows), (unsigned long long)wrong, (unsigned long long)lost, bad, nq,
                    (unsigned long long)(loads - loads0));
        ok = ok && !bad;
        clear();
    }
    uint64_t loads0 = 0;
    void clear() { for (uint32_t q = 0; q < 11; ++q) std::memset(st(q), 0, 32); loads0 = e.kv_spill.stat_loads; }

    void fill(uint32_t base, uint32_t p0, uint32_t p1) {  // what a prefill leaves behind (the content is defined in standin/qsa.comp)
        for (uint32_t p = p0; p < p1; p += 4) {
            e.kv_spill.ensure_write_range(base + p, 4);
            const uint32_t s = static_cast<uint32_t*>(e.kv_map_buf.map)[(base + p) / 4];
            for (uint32_t q = 0; q < 11; ++q)
                for (uint32_t j = 0; j < 4; ++j) {
                    auto* row = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(q < 10 ? e.qsa_kv_buf.map : e.mtp_kv_buf.map) + (uint64_t(q % 10) * e.res_ctx + s * 4 + j) * 528);
                    for (uint32_t i = 0; i < 132; ++i) row[i] = ((p + j) * 2654435761u) ^ ((q + 1) << 24) ^ (i * 40503u);
                }
        }
    }

    bool agents(uint32_t n) {  // four conversations in one window
        e.reset();
        for (uint32_t s = 0; s < 4; ++s) {
            fill(s * e.slot_ctx, 0, n);
            e.slots[s].pos = n;
        }
        CHECK(e.kv_spill.has_spilled());
        clear();
        for (int hybrid = 0; hybrid < 2; ++hybrid) {
            e.has_pooled_layers = hybrid;
            for (uint32_t nb = 1; nb <= 4; ++nb)
                for (int i = 0; i < 2; ++i) {
                    const uint32_t ids[4] = {0, 1, 2, 3}, t[4] = {tok(), tok(), tok(), tok()};
                    e.batch_step(ids + (4 - nb), t, nb, i > 0);
                }
            report(hybrid ? "4 agents, step, hybrid" : "4 agents, step", 0, 10);
            for (uint32_t s = 0; s < 4; ++s) {
                std::vector<uint32_t> t(27);
                for (auto& x : t) x = tok();
                e.prefill_slot(s, t.data(), 27, s & 1);
            }
            report(hybrid ? "4 agents, prefill, hybrid" : "4 agents, prefill", 4, 10);
        }
        e.has_pooled_layers = false;
        return ok;
    }

    bool go(uint32_t n) {
        fill(0, e.pos, n);
        e.pos = n;
        CHECK(e.kv_spill.has_spilled());
        clear();
        for (int mode = 0; mode < 3; ++mode) {  // recorded once, recorded each time (experts on the SSD), profiled
            e.has_pooled_layers = mode == 1;
            e.opt.prof = mode == 2;
            const char* names[3][3] = {{"step", "verify + drafts", "prefill"}, {"step, hybrid", "verify + drafts, hybrid", "prefill, hybrid"}, {"step, --prof", "verify + drafts, --prof", "prefill, --prof"}};
            for (int i = 0; i < 6; ++i) {
                e.step(tok(), i % 3 != 0);
                mtp_rows(e.pos - 1, e.pos);
            }
            report(names[mode][0]);
            for (int i = 0; i < 6; ++i) {
                const uint32_t nb = 2 + uint32_t(i) % 3, p = e.pos;
                for (uint32_t k = 0; k < nb; ++k) e.mtp_step(tok(), p + k, k == 0);
                uint32_t v[4] = {tok(), tok(), tok(), tok()};
                e.verify_batch(v, nb, i % 4 != 0);
                e.commit_verify(1 + rng() % nb);
            }
            report(names[mode][1]);
            for (uint32_t k : {16u, 16u, 11u}) {  // two full chunks and the end of a prompt
                std::vector<uint32_t> t(k), nx(k);
                for (auto& x : t) x = tok();
                e.prefill_chunk(t.data(), k, k < 16u, nx.data(), k);
            }
            report(names[mode][2], 4);
        }
        e.has_pooled_layers = false;
        e.opt.prof = false;
        return ok;
    }
};

static void make_dir(const fs::path& d, const char* real, const fs::path& standin) {
    fs::create_directories(d / "spv");
    fs::create_directories(d / "store");
    make_model(d);
    for (auto& f : fs::directory_iterator(real)) fs::copy_file(standin / "noop.spv", d / "spv" / f.path().filename());
    fs::copy_file(standin / "idx_select.spv", d / "spv" / "qwen4_idx_select.spv", fs::copy_options::overwrite_existing);
    fs::copy_file(standin / "qsa.spv", d / "spv" / "qwen4_qsa_q4.spv", fs::copy_options::overwrite_existing);
}

int main(int argc, char** argv) {
    const bool model_only = argc == 5 && !std::strcmp(argv[1], "--make-model");  // for test_serve.py: --make-model <dir> <real> <stand-ins>
    CHECK(argc == 3 || model_only);
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try { vk::Ctx c; } catch (const std::exception& ex) { std::printf("skipped: %s\n", ex.what()); return 77; }
    if (model_only) { make_dir(argv[2], argv[3], argv[4]); return 0; }
    const fs::path d = fs::current_path() / ("kv_decode_" + std::to_string(::getpid()));
    int rc = 1;
    try {
        make_dir(d, argv[1], argv[2]);
        rc = 0;
        for (uint32_t win : {4096u, 12288u}) {  // the small window cannot hold the selections of 4 tokens, or of a chunk, together
            ::setenv("QWEN4_RES_CTX_CAP", std::to_string(win).c_str(), 1);
            EngineOpts o;
            o.dir = d; o.prefix = "t"; o.shaders = d / "spv"; o.max_ctx = 32768; o.kv_bits = 4; o.mtp = true; o.sparse_idx = true;
            o.kv_store = d / "store"; o.prefill_chunk = 16; o.prof = true;
            Run r(o);
            CHECK(r.e.res_ctx == win);
            const uint32_t ctx = 24000;
            std::printf("window %u tokens, context %u, %s:\n", win, ctx, r.e.ctx.props.deviceName);
            if (!r.go(ctx) || !r.agents(7000)) rc = 1;
        }
    } catch (const std::exception& ex) { std::fprintf(stderr, "FAIL: %s\n", ex.what()); rc = 1; }
    fs::remove_all(d);
    std::puts(rc ? "FAIL: layers attended without blocks they selected" : "kv_decode: OK");
    return rc;
}
