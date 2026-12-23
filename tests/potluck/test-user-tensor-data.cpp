// Potluck fork, change 1 follow-up: llama_model_init_from_user's set_tensor_data callback is called from the parallel
// loader's threads (one per model context). The callback need not be thread-safe: mtmd's seeks and reads one shared
// stream. This test loads a model through such a callback (one shared std::ifstream, seekg + read) with the layers on
// RPC workers, so there are at least two contexts and two loader threads, and checks:
//   - the callback never runs on two threads at once;
//   - it is called once per tensor;
//   - the logits of a short prompt match the same model loaded from the file (to float rounding: libllama adds
//     zero biases and unit rope factors that the file does not have).
//
//   test-user-tensor-data <model.gguf> <host:port>[,<host:port>...]

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

struct user_data {
    std::ifstream        in;
    gguf_context *       meta = nullptr;
    size_t               data_offset = 0;
    std::atomic<int>     inside{0};
    std::atomic<int>     max_inside{0};
    std::atomic<int64_t> n_calls{0};
    std::atomic<int64_t> n_found{0};
    std::atomic<bool>    read_failed{false};
    std::mutex               names_mutex;
    std::vector<std::string> missing; // tensors libllama made that the file does not have
};

static void set_tensor_data(ggml_tensor * tensor, void * p) {
    auto & ud = *(user_data *) p;
    const int now = ++ud.inside;
    int prev = ud.max_inside.load();
    while (now > prev && !ud.max_inside.compare_exchange_weak(prev, now)) {}
    ud.n_calls++;

    const int64_t id = gguf_find_tensor(ud.meta, ggml_get_name(tensor));
    if (id < 0) {
        // optional tensors that libllama creates itself (biases, scales): neutral values, as mtmd gives them, so the
        // model computes what the file's model computes
        const std::string name = ggml_get_name(tensor);
        {
            std::lock_guard<std::mutex> lk(ud.names_mutex);
            ud.missing.push_back(name);
        }
        if (tensor->type != GGML_TYPE_F32) {
            ud.read_failed = true;
        } else {
            const bool one = (name.size() >= 5 && name.compare(name.size() - 5, 5, "scale") == 0) ||
                             name == "rope_freqs.weight";
            std::vector<float> w(ggml_nelements(tensor), one ? 1.0f : 0.0f);
            ggml_backend_tensor_set(tensor, w.data(), 0, ggml_nbytes(tensor));
        }
    } else {
        ud.n_found++;
        std::vector<char> buf(ggml_nbytes(tensor));
        // as mtmd does: one stream, seek then read, two separate steps
        ud.in.seekg((std::streamoff) (ud.data_offset + gguf_get_tensor_offset(ud.meta, id)));
        // widen the window in which an unserialised caller would interleave
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ud.in.read(buf.data(), (std::streamsize) buf.size());
        if (!ud.in) {
            ud.read_failed = true;
        } else {
            ggml_backend_tensor_set(tensor, buf.data(), 0, buf.size());
        }
    }
    --ud.inside;
}

static std::vector<float> run_logits(llama_model * model) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 64;
    cp.n_batch   = 64;
    cp.n_ubatch  = 64;
    cp.n_threads = 2;
    cp.n_threads_batch = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        return {};
    }
    const std::vector<llama_token> prompt = {1, 300, 301, 302, 303, 304, 305, 306};
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    int32_t last = -1;
    for (size_t i = 0; i < prompt.size(); i++) {
        last = llama_batch_ext_add_token(batch, 0, prompt[i]);
        const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
        llama_batch_ext_set_pos(batch, last, pos);
    }
    llama_batch_ext_set_output_logits(batch, last, true);
    std::vector<float> out;
    if (last >= 0 && llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0) {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
        const float * l = llama_get_logits_ith(ctx, -1);
        out.assign(l, l + n_vocab);
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    return out;
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <model.gguf> <host:port>[,...]\n", argv[0]);
        return 2;
    }
    const std::string path = argv[1];

    ggml_backend_load_all();
    ggml_backend_reg_t rpc_reg = ggml_backend_reg_by_name("RPC");
    if (!rpc_reg) {
        fprintf(stderr, "FAIL: no RPC backend\n");
        return 1;
    }
    typedef ggml_backend_reg_t (*add_server_t)(const char *);
    auto add_server = (add_server_t) ggml_backend_reg_get_proc_address(rpc_reg, "ggml_backend_rpc_add_server");
    std::vector<ggml_backend_dev_t> devs;
    std::stringstream ss(argv[2]);
    for (std::string ep; std::getline(ss, ep, ',');) {
        ggml_backend_reg_t reg = add_server ? add_server(ep.c_str()) : nullptr;
        if (!reg) {
            fprintf(stderr, "FAIL: cannot connect to RPC server %s\n", ep.c_str());
            return 1;
        }
        for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); i++) {
            devs.push_back(ggml_backend_reg_dev_get(reg, i));
        }
    }
    devs.push_back(nullptr);

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.devices      = devs.data();
    mp.n_gpu_layers = 99;
    mp.load_mode       = LLAMA_LOAD_MODE_NONE; // both as llama_model_init_from_user sets them
    mp.use_extra_bufts = false;

    // reference: the same model and devices, loaded from the file
    llama_model * ref_model = llama_model_load_from_file(path.c_str(), mp);
    if (!ref_model) {
        fprintf(stderr, "FAIL: cannot load %s\n", path.c_str());
        return 1;
    }
    const std::vector<float> ref = run_logits(ref_model);
    llama_model_free(ref_model);

    user_data ud;
    gguf_init_params gp = { /*no_alloc*/ true, /*ctx*/ nullptr };
    ud.meta = gguf_init_from_file(path.c_str(), gp);
    if (!ud.meta) {
        fprintf(stderr, "FAIL: cannot read the metadata of %s\n", path.c_str());
        return 1;
    }
    ud.data_offset = gguf_get_data_offset(ud.meta);
    ud.in.open(path, std::ios::binary);

    llama_model * model = llama_model_init_from_user(ud.meta, set_tensor_data, &ud, mp);
    if (!model) {
        fprintf(stderr, "FAIL: llama_model_init_from_user failed\n");
        return 1;
    }
    const std::vector<float> got = run_logits(model);
    llama_model_free(model);

    const int64_t n_tensors = gguf_get_n_tensors(ud.meta);
    gguf_free(ud.meta);

    int rc = 0;
    printf("callback calls %lld (%lld file tensors, %zu made by libllama), file tensors %lld, max concurrent callbacks %d\n",
           (long long) ud.n_calls.load(), (long long) ud.n_found.load(), ud.missing.size(), (long long) n_tensors,
           ud.max_inside.load());
    for (size_t i = 0; i < ud.missing.size() && i < 8; i++) {
        printf("  made by libllama: %s\n", ud.missing[i].c_str());
    }
    if (ud.max_inside.load() != 1) {
        fprintf(stderr, "FAIL: set_tensor_data ran on %d threads at once\n", ud.max_inside.load());
        rc = 1;
    }
    if (ud.n_found.load() != n_tensors) {
        fprintf(stderr, "FAIL: %lld callback calls for the %lld tensors of the file\n", (long long) ud.n_found.load(), (long long) n_tensors);
        rc = 1;
    }
    if (ud.read_failed.load()) {
        fprintf(stderr, "FAIL: a tensor read in the callback failed\n");
        rc = 1;
    }
    // the zero biases and unit rope factors add ops the file's model does not have, so allow float rounding; a weight
    // read from the wrong offset changes the logits far more than that
    if (ref.empty() || got.size() != ref.size()) {
        fprintf(stderr, "FAIL: no logits (%zu vs %zu values)\n", got.size(), ref.size());
        rc = 1;
    } else {
        double max_ref = 0.0, max_diff = 0.0;
        bool finite = true;
        for (size_t i = 0; i < ref.size(); i++) {
            finite = finite && std::isfinite(ref[i]) && std::isfinite(got[i]);
            max_ref  = std::max(max_ref,  (double) std::fabs(ref[i]));
            max_diff = std::max(max_diff, (double) std::fabs(ref[i] - got[i]));
        }
        const bool same = memcmp(ref.data(), got.data(), ref.size() * sizeof(float)) == 0;
        printf("logits: %s, max |diff| %.3g, max |ref| %.3g\n", same ? "bit-identical" : "differ", max_diff, max_ref);
        if (!finite || max_diff > 1e-4 * std::max(1.0, max_ref)) {
            fprintf(stderr, "FAIL: logits differ from the model loaded from the file\n");
            rc = 1;
        }
    }
    if (rc == 0) {
        printf("ok\n");
    }
    llama_backend_free();
    return rc;
}
