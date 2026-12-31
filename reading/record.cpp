// Records queries, keys and values of the attention while the engine reads a stretch of a long chat.
// usage: record model.gguf state-file tokens.txt conversation out_prefix start...      (llm-sampling-study REQ-0020)
// The saved chat is cut back to start tokens, the next N=512 are read, and every EVERY=4th layer is written to out_prefix.<start>.<layer>:
// int32 n_q, n_cells, n_head, n_kv, d; F32 q[head][n_q][d]; F16 k[cell][kv][d], v[cell][kv][d]; F32 exact result [n_q][head][d]
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>
static std::string prefix; static int every = 4, n_cells = 0;
static bool watch(ggml_tensor * t, bool ask, void *) {
    if (t->op != GGML_OP_FLASH_ATTN_EXT) { return !ask; }
    const ggml_tensor * q = t->src[0], * k = t->src[1], * v = t->src[2], * rows = t->src[5];
    const ggml_tensor * c = k; while (c->view_src) { c = c->view_src; }
    const int il = atoi(strrchr(c->name, 'l') + 1);
    if (ask) { return il%every == 0; }
    if (il%every != 0) { return true; }
    std::ofstream f(prefix + "." + std::to_string(il), std::ios::binary);
    const int32_t head[5] = { (int32_t) q->ne[1], n_cells, (int32_t) q->ne[2], (int32_t) k->ne[2], (int32_t) k->ne[0] };
    f.write((const char *) head, sizeof(head));
    for (int h = 0; h < head[2]; ++h) { for (int i = 0; i < head[0]; ++i) { f.write((const char *) q->data + h*q->nb[2] + i*q->nb[1], q->ne[0]*4); } }
    for (const ggml_tensor * x : { k, v }) { for (int i = 0; i < n_cells; ++i) { const int64_t r = rows ? ((const int32_t *) rows->data)[i] : i; for (int h = 0; h < head[3]; ++h) { f.write((const char *) x->data + r*x->nb[1] + h*x->nb[2], x->ne[0]*2); } } }
    f.write((const char *) t->data, ggml_nbytes(t));
    return true;
}
int main(int argc, char ** argv) {
    if (argc < 7) { return 1; }
    llama_backend_init(); llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) { fputs(s, stderr); } }, nullptr);
    if (getenv("EVERY")) { every = atoi(getenv("EVERY")); }
    const int n = getenv("N") ? atoi(getenv("N")) : 512;
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; llama_model * m = llama_model_load_from_file(argv[1], mp);
    std::ifstream sf(argv[2], std::ios::binary); const std::vector<uint8_t> state((std::istreambuf_iterator<char>(sf)), {});
    std::ifstream tf(argv[3]); std::string line; for (int i = 0; i <= atoi(argv[4]); ++i) { std::getline(tf, line); }
    std::istringstream in(line); std::vector<int> tok; for (int x; in >> x; ) { tok.push_back(x); } tok.erase(tok.begin());
    auto cp = llama_context_default_params(); cp.n_ctx = tok.size() + 512; cp.n_batch = cp.n_ubatch = n; cp.n_threads = cp.n_threads_batch = 4; cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = true; cp.op_offload = false; cp.cb_eval = watch; llama_context * c = llama_init_from_model(m, cp);
    if (!m || !c || state.empty()) { return 1; }
    llama_batch b = llama_batch_init(n, 0, 1);
    for (int a = 6; a < argc; ++a) {
        const int start = atoi(argv[a]); auto mem = llama_get_memory(c);
        llama_memory_clear(mem, true); if (!llama_state_seq_set_data(c, state.data(), state.size(), 0)) { return 1; }
        llama_memory_seq_rm(mem, 0, start, -1); prefix = std::string(argv[5]) + "." + argv[a]; n_cells = start + n;
        b.n_tokens = n; for (int i = 0; i < n; ++i) { b.token[i] = tok[start + i]; b.pos[i] = start + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == n - 1; }
        if (llama_decode(c, b)) { return 1; } llama_synchronize(c); printf("%s\n", prefix.c_str()); fflush(stdout);
    }
}
