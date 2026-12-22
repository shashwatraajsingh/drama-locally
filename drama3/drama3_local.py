# /// script
# requires-python = ">=3.9"
# dependencies = ["numpy"]
# ///
"""Speak a passage with Fish Audio Drama 3 on your own machine, through speech.cpp.

  uv run drama3_local.py                        the plain and the directed take
  uv run drama3_local.py --text-file mine.txt   your own text
  uv run drama3_local.py --voice "deep, low male voice" --seed 7
  uv run drama3_local.py --low-memory           under about 24 GB of memory (Linux or macOS)

The first run downloads the model (20.8 GB). Open drama3_out/index.html to listen.

Without --low-memory, install speech.cpp first:
  macOS (Apple silicon) or Linux x86-64:
    curl -fsSL https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.sh | sh
  Windows, in PowerShell:
    irm https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.ps1 | iex
With --low-memory, the script builds a patched copy instead, which reads weights from disk as it needs them.
That needs git, CMake 3.20+ and a C++17 compiler, and a fast SSD helps.

Weights: Fish Audio Community License 1.0. Commercial use is free only under USD 500,000 yearly revenue.
"""
import argparse, html, os, shutil, subprocess, sys, wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PLAIN = """The call came at 6:45 in the morning, and nobody was ready for it. \
"You're not going to believe this," she said, almost laughing. "It works. It actually works!"

I sat down. For three years, we had been told it was impossible: too slow, too expensive, too strange. \
And now? Now it was running on a second-hand laptop, on a kitchen table, for less than $40.

So, what do you do when the thing you were chasing finally stops running? \
Honestly, I don't know. But I made some coffee, opened the window, and listened."""

# [Square brackets] direct what follows; <emphasis>, <soft>, <whisper>, <slow> and <fast> wrap single words.
DIRECTED = """The call came at 6:45 in the morning, and nobody was ready for it. \
[breathless, almost laughing] "You're not going to believe this," she said, almost laughing. \
[laughs] "It works. It <emphasis>actually</emphasis> works!"

[slow, stunned] I sat down. [sighs] For three years, we had been told it was impossible: too slow, too expensive, \
too strange. [short pause] And now? [quiet wonder] Now it was running on a second-hand laptop, on a kitchen table, \
for less than $40.

[thoughtful, gentle] So, what do you do when the thing you were chasing finally stops running? \
[soft chuckle] Honestly, I don't know. [calm, at peace] But I made some coffee, opened the window, \
<soft>and listened.</soft>"""

REPO = "https://github.com/nyosegawa/speech.cpp"
COMMIT = "d3eba60fb4de349c8f182c892065f46aa15defec"  # 0.20.0, which the patch was made and tested on
PATCH = r"""diff --git a/src/common/model-file.cpp b/src/common/model-file.cpp
index 39d5834..ca28706 100644
--- a/src/common/model-file.cpp
+++ b/src/common/model-file.cpp
@@ -4,12 +4,20 @@
 #include <cctype>
 #include <climits>
 #include <cstdio>
+#include <cstdlib>
 #include <cstring>
 #include <filesystem>
 #include <functional>
 #include <set>
 #include <stdexcept>
 
+#ifndef _WIN32
+#include <fcntl.h>
+#include <sys/mman.h>
+#include <sys/stat.h>
+#include <unistd.h>
+#endif
+
 #include "error.h"
 #include "json.h"
 #include "log.h"
@@ -256,6 +264,30 @@ void ModelFile::allocate(const std::function<ggml_backend_t(const std::string &
         by_name_.emplace(name, t);
     }
     for (size_t i = 0; i < backends.size(); i++) {
+#ifndef _WIN32
+        // Local change: with SPEECH_MMAP set, CPU weights are mapped from the file, so a file larger than RAM can be used.
+        ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
+        if (std::getenv("SPEECH_MMAP") && dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
+            const int fd = ::open(path_.c_str(), O_RDONLY);
+            struct stat st;
+            if (fd < 0 || fstat(fd, &st) != 0) throw Error(Fault::Io, "cannot open " + path_);
+            void * base = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
+            ::close(fd);
+            if (base == MAP_FAILED) throw Error(Fault::OutOfMemory, "cannot map " + path_);
+            buffers_.emplace_back(ggml_backend_cpu_buffer_from_ptr(base, (size_t) st.st_size), ggml_backend_buffer_free);
+            ggml_backend_buffer_set_usage(buffers_.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
+            const size_t data = gguf_get_data_offset(gguf_.get());
+            for (ggml_tensor * t = ggml_get_first_tensor(kept_[i].get()); t; t = ggml_get_next_tensor(kept_[i].get(), t)) {
+                const size_t at = data + gguf_get_tensor_offset(gguf_.get(), gguf_find_tensor(gguf_.get(), t->name));
+                if (at + ggml_nbytes(t) > (size_t) st.st_size) throw file_error(path_ + " is shorter than its header says");
+                if (ggml_backend_tensor_alloc(buffers_.back().get(), t, (char *) base + at) != GGML_STATUS_SUCCESS) {
+                    throw Error(Fault::OutOfMemory, "cannot place the tensors of " + path_);
+                }
+                mapped_.insert(t->name);
+            }
+            continue;
+        }
+#endif
         buffers_.emplace_back(ggml_backend_alloc_ctx_tensors(kept_[i].get(), backends[i]), ggml_backend_buffer_free);
         if (!buffers_.back()) throw Error(Fault::OutOfMemory, "cannot allocate the weights of " + path_ + " on " + ggml_backend_name(backends[i]));
         ggml_backend_buffer_set_usage(buffers_.back().get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
@@ -270,7 +302,7 @@ void ModelFile::load() {
     for (int64_t i = 0; i < gguf_get_n_tensors(gguf_.get()); i++) {
         const char * name = gguf_get_tensor_name(gguf_.get(), i);
         const auto it = by_name_.find(name);
-        if (it == by_name_.end()) continue;
+        if (it == by_name_.end() || mapped_.count(name)) continue;
         ggml_tensor * t = it->second;
         const size_t size = ggml_nbytes(t);
         bool read = seek_file(f.get(), data_offset + gguf_get_tensor_offset(gguf_.get(), i));
diff --git a/src/common/model-file.h b/src/common/model-file.h
index 66edcde..524553f 100644
--- a/src/common/model-file.h
+++ b/src/common/model-file.h
@@ -7,6 +7,7 @@
 #include <map>
 #include <memory>
 #include <optional>
+#include <set>
 #include <string>
 #include <unordered_map>
 #include <vector>
@@ -189,6 +190,8 @@ private:
     std::unordered_map<std::string, ggml_tensor *> by_name_;
     /** The buffers of the loaded tensors, one for each context of kept_. */
     std::vector<std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>> buffers_;
+    /** Local change: the tensors mapped from the file, which load() leaves alone. */
+    std::set<std::string> mapped_;
 };
 
 /**
"""


def run(*cmd, **kw):
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def build_low_memory(src):
    """Build speech.cpp with a change that maps the weights from the file instead of copying them into memory."""
    if os.name == "nt":
        raise SystemExit("--low-memory does not work on Windows itself; run it inside WSL.")
    binary = src / "build" / "speech"
    if binary.exists():
        return binary
    missing = [t for t in ("git", "cmake") if not shutil.which(t)]
    if missing:
        raise SystemExit("--low-memory needs " + " and ".join(missing) + " installed.")
    print("Building the patched speech.cpp (a few minutes, once)...", flush=True)
    if not (src / ".patched").exists():
        src.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", cwd=src)
        run("git", "fetch", "-q", "--depth", "1", REPO, COMMIT, cwd=src)
        run("git", "checkout", "-q", "-f", "FETCH_HEAD", cwd=src)
        run("git", "submodule", "update", "-q", "--init", "--recursive", "--depth", "1", cwd=src)
        run("git", "apply", "-", cwd=src, input=PATCH.encode())
        (src / ".patched").touch()
    run("cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", cwd=src, stdout=subprocess.DEVNULL)
    run("cmake", "--build", "build", "--target", "speech-cli", "-j", os.cpu_count() or 4, cwd=src, stdout=subprocess.DEVNULL)
    return binary


def preload(path):
    """Read as much of the model as fits into the system's file cache, in big blocks, which beats reading it piecemeal."""
    block = 16 << 20
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    size = min(os.path.getsize(path), int(memory * 0.75))
    print(f"Reading {size / 1e9:.0f} GB of the model into memory...", flush=True)

    def read(at):
        with open(path, "rb", buffering=0) as f:
            f.seek(at)
            f.read(block)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read, range(0, size, block)))


def level(path):
    """Match loudness as phonon_compare.py does, because the louder clip tends to win a listening test."""
    with wave.open(str(path), "rb") as f:
        rate, pcm = f.getframerate(), np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768
    voiced = pcm[np.abs(pcm) > 0.01]
    if not voiced.size:
        raise SystemExit(f"{path} is silent; try another --seed")
    pcm = pcm * min(0.1 / float(np.sqrt(np.mean(voiced ** 2))), 0.97 / float(np.max(np.abs(pcm))))
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--text-file", type=Path, help="your own text, which may hold directions")
    p.add_argument("--voice", default="warm female narrator", help="the voice described in words")
    p.add_argument("--seed", type=int, default=42, help="another seed gives another voice and reading")
    p.add_argument("--model", default="drama-3", help="a downloaded .gguf, or drama-3:q8_0 for a larger type")
    p.add_argument("--low-memory", action="store_true", help="read the weights from disk as needed, on the CPU")
    p.add_argument("--speech", help="path of the speech program, if it is not on PATH")
    p.add_argument("--out", type=Path, default=Path("drama3_out"))
    a = p.parse_args()

    texts = {a.text_file.stem: a.text_file.read_text(encoding="utf-8").strip()} if a.text_file else {"plain": PLAIN, "directed": DIRECTED}
    env, extra = dict(os.environ), []
    if a.low_memory:
        speech = build_low_memory(Path("speech.cpp-lowmem").resolve())
        env["SPEECH_MMAP"], extra = "1", ["--device", "cpu"]
        if not Path(a.model).is_file():
            fetched = subprocess.run([str(speech), "pull", a.model], check=True, stdout=subprocess.PIPE, text=True).stdout
            a.model = fetched.strip().splitlines()[-1]
        preload(a.model)
    else:
        speech = a.speech or shutil.which("speech")
        if not speech:
            sys.exit("speech.cpp is not installed or not on PATH. See the top of this file, or use --low-memory.")

    a.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, text in texts.items():
        wav = a.out / f"drama3_{name}.wav"
        print(f"Rendering {wav.name}...", flush=True)
        run(speech, "tts", a.model, "--voice", "none", "--seed", a.seed, *extra, "-o", wav, "--", f"[{a.voice}] {text}", env=env)
        level(wav)
        rows.append(f"<h2>{html.escape(name)}</h2><audio controls src='{html.escape(wav.name, quote=True)}'></audio>"
                    f"<p style='white-space:pre-wrap'>{html.escape(text)}</p>")
    (a.out / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Drama 3 takes</title>"
        "<body style='font:16px system-ui;max-width:42rem;margin:2rem auto;padding:0 1rem'>"
        "<h1>Drama 3 takes</h1><p>Built with Fish Audio.</p>" + "".join(rows), encoding="utf-8")
    print(f"Done. Open {(a.out / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
