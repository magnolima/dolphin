// Test-only CPU reference for llama.cpp b13385. Build next to its Windows DLLs.
// Input lines: number of prefill tokens followed by the full token sequence.
#define NOMINMAX
#include <windows.h>
#include "llama.h"
#include <fstream>
#include <sstream>
#include <vector>
#include <iostream>

#define IMPORT(module, fn) auto fn = reinterpret_cast<decltype(&::fn)>(GetProcAddress(module, #fn)); \
    if (!fn) { std::cerr << "Missing symbol " #fn; return 2; }

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    auto gg = LoadLibraryW(L"ggml.dll");
    auto lib = LoadLibraryW(L"llama.dll");
    IMPORT(gg, ggml_backend_load_all)
    IMPORT(lib, llama_backend_init)
    IMPORT(lib, llama_model_default_params)
    IMPORT(lib, llama_context_default_params)
    IMPORT(lib, llama_model_load_from_file)
    IMPORT(lib, llama_init_from_model)
    IMPORT(lib, llama_model_get_vocab)
    IMPORT(lib, llama_vocab_n_tokens)
    IMPORT(lib, llama_get_memory)
    IMPORT(lib, llama_memory_clear)
    IMPORT(lib, llama_decode)
    IMPORT(lib, llama_get_logits)
    IMPORT(lib, llama_free)
    IMPORT(lib, llama_model_free)
    IMPORT(lib, llama_backend_free)
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 3;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) return 4;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::ofstream out(argv[2], std::ios::binary);
    std::string line;
    while (std::getline(std::cin, line)) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::istringstream in(line);
        int prompt, id;
        if (!(in >> prompt)) return 5;
        std::vector<llama_token> ids;
        while (in >> id) ids.push_back(id);
        if (prompt < 1 || prompt > int(ids.size()) || ids.size() > cp.n_ctx) return 6;
        std::vector<int8_t> logits(ids.size(), 1);
        for (int start = 0; start < int(ids.size()); ) {
            llama_batch batch{};
            batch.n_tokens = start ? 1 : prompt;
            batch.token = ids.data() + start;
            batch.logits = logits.data();
            if (llama_decode(ctx, batch)) return 7;
            auto scores = llama_get_logits(ctx);
            if (!scores || !out.write(reinterpret_cast<char *>(scores), size_t(batch.n_tokens)*vocab*sizeof(float))) return 8;
            start += batch.n_tokens;
        }
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
