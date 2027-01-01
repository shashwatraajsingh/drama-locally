// Checks mmap.patch without the 20.8 GB model: writes a tiny GGUF file, loads it copied and mapped through
// speech.cpp's own ModelFile, and compares the two. check.sh builds and runs it.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "error.h"
#include "ggml-cpu.h"
#include "model-file.h"

static int failures = 0;

static void expect(bool ok, const char * what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what);
    failures += !ok;
}

static const Storage kStorage = float32_storage();
static std::vector<TensorSpec> specs() {
    return {{"a", {7, 3}, kStorage}, {"b", {1024, 300}, kStorage}};
}
static const Layout kLayout = {"lowmem-check", 1, "run check.sh again", [](const ModelFile &) { return specs(); }};

static void write_model(const std::string & path) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_empty(), gguf_free);
    gguf_set_val_str(gguf.get(), "general.architecture", "lowmem-check");
    gguf_set_val_u32(gguf.get(), "speech.layout", 1);
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(ggml_init({4 << 20, nullptr, false}), ggml_free);
    int value = 0;
    for (const TensorSpec & spec : specs()) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, spec.shape.ne[0], spec.shape.ne[1]);
        ggml_set_name(t, spec.name.c_str());
        for (int64_t i = 0; i < ggml_nelements(t); i++) ((float *) t->data)[i] = (float) value++;
        gguf_add_tensor(gguf.get(), t);
    }
    if (!gguf_write_to_file(gguf.get(), path.c_str(), false)) throw std::runtime_error("cannot write " + path);
}

static std::vector<float> values(const ModelFile & m, const char * name) {
    const ggml_tensor * t = m.tensor(name);
    std::vector<float> out((size_t) ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, ggml_nbytes(t));
    return out;
}

static bool is_mapped(const ModelFile & m) {
    return std::string(ggml_backend_buffer_name(m.tensor("b")->buffer)) == "CPU_Mapped";
}

/** How often the file is mapped into this process, or -1 where there is no /proc to ask. */
static int mappings(const std::string & path) {
    std::ifstream maps("/proc/self/maps");
    if (!maps) return -1;
    int n = 0;
    for (std::string line; std::getline(maps, line);) n += line.find(path) != std::string::npos;
    return n;
}

int main() {
    namespace fs = std::filesystem;
    const std::string path = (fs::canonical(fs::temp_directory_path()) / "lowmem-check.gguf").string();
    write_model(path);
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> cpu(ggml_backend_cpu_init(), ggml_backend_free);

    unsetenv("SPEECH_MMAP");
    std::vector<float> a, b;
    {
        const ModelFile copied(path, cpu.get(), kLayout);
        a = values(copied, "a"), b = values(copied, "b");
        expect(!is_mapped(copied), "weights are copied when SPEECH_MMAP is not set");
    }
    for (const char * off : {"", "0"}) {
        setenv("SPEECH_MMAP", off, 1);
        expect(!is_mapped(ModelFile(path, cpu.get(), kLayout)), *off ? "SPEECH_MMAP=0 is off" : "an empty SPEECH_MMAP is off");
    }

    setenv("SPEECH_MMAP", "1", 1);
    const int before = mappings(path);
    {
        const ModelFile mapped(path, cpu.get(), kLayout);
        expect(is_mapped(mapped), "SPEECH_MMAP=1 maps the weights");
        expect(values(mapped, "a") == a && values(mapped, "b") == b && a[20] == 20 && b.back() == 307220, "mapped weights equal copied ones");
        const ModelFile copy(mapped, cpu.get(), {});
        expect(!is_mapped(copy) && values(copy, "b") == b, "a copy of a mapped model gets memory of its own");
        if (before >= 0) expect(mappings(path) == before + 1, "the file is mapped once");
    }
    if (before >= 0) expect(mappings(path) == before, "the mapping is released with the model");

    const int held = mappings(path);
    fs::resize_file(path, fs::file_size(path) - 4096);
    bool refused = false;
    try {
        const ModelFile cut(path, cpu.get(), kLayout);
    } catch (const Error &) {
        refused = true;
    }
    expect(refused, "a file cut short is refused");
    if (held >= 0) expect(mappings(path) == held, "a refused file is not left mapped");

    fs::remove(path);
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures != 0;
}
