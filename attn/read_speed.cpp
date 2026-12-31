// How fast does the engine read a prompt when a saved chat is already in memory? usage: read_speed model.gguf threads batch state-file...   ("-" = empty memory)
// g++ -std=c++17 -O2 -I$L/include -I$L/ggml/include attn/read_speed.cpp -L$L/build/bin -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin -o read_speed   (L = llama.cpp)
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    llama_backend_init(); llama_log_set([](ggml_log_level l, const char * s, void *) { if (l == GGML_LOG_LEVEL_ERROR) fputs(s, stderr); }, nullptr);
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0; llama_model * m = llama_model_load_from_file(argv[1], mp); if (!m) return 1;
    const int nb = atoi(argv[3]), nv = llama_vocab_n_tokens(llama_model_get_vocab(m));
    auto cp = llama_context_default_params(); cp.n_ctx = 31000; cp.n_batch = cp.n_ubatch = nb; cp.n_threads = cp.n_threads_batch = atoi(argv[2]); cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; cp.kv_unified = true; cp.op_offload = false; llama_context * c = llama_init_from_model(m, cp); if (!c) return 1;
    llama_batch b = llama_batch_init(nb, 0, 1); auto mem = llama_get_memory(c);
    for (int a = 4; a < argc; ++a) {
        llama_memory_clear(mem, true); int pos = 0;
        if (std::string(argv[a]) != "-") { std::ifstream f(argv[a], std::ios::binary); std::vector<uint8_t> s((std::istreambuf_iterator<char>(f)), {}); if (!llama_state_seq_set_data(c, s.data(), s.size(), 0)) return 1; pos = llama_memory_seq_pos_max(mem, 0) + 1; }
        b.n_tokens = nb; for (int i = 0; i < nb; ++i) { b.token[i] = (7919*(pos + i) + 13)%nv; b.pos[i] = pos + i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i == nb - 1; }
        auto t0 = std::chrono::steady_clock::now(); if (llama_decode(c, b)) return 1; llama_synchronize(c); double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("%-18s %5d tokens before: %6.1f tokens/s, %5.1f ms per token\n", argv[1], pos, nb/s, 1e3*s/nb); fflush(stdout);
    }
}
