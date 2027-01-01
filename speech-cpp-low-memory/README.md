# speech.cpp low-memory patch

[speech.cpp](https://github.com/nyosegawa/speech.cpp) copies a whole model into memory. With this patch and the
environment variable `SPEECH_MMAP=1`, it maps CPU weights from the file instead, so a model larger than memory can run.

## How it works

- **The file is mapped read-only.** Each weight points at its place in the file, and nothing is copied at load.
- **The system decides what stays in memory.** It reads a page when a step first touches it, and can drop it again
  without writing anything back, because the file already holds it.
- **Drama 3 suits this** because it is a mixture of experts that uses only about 3B of its 35B parameters at each step.
  A model that reads all its weights at every step would wait for the disk each time.
- **The mapping lives as long as the model.** It is declared before the buffers that point into it, so it is released
  after them.
- **A copy of a loaded model gets memory of its own**, because speech.cpp writes to it and the mapping is read-only.

The change is in `src/common/model-file.cpp` and its header, and does nothing unless `SPEECH_MMAP` is set to something
other than `0`.

## Build

`../drama3/drama3_local.py --low-memory` contains this same patch and applies it for you. Use these steps only to build
it by hand, on Linux or macOS, starting in this folder:

```sh
git clone https://github.com/nyosegawa/speech.cpp
cd speech.cpp
git checkout d3eba60fb4de349c8f182c892065f46aa15defec
git submodule update --init --recursive
git apply ../mmap.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target speech-cli -j 4
SPEECH_MMAP=1 build/speech tts drama-3 --device cpu --voice none -o out.wav "[laughs] It works."
```

## Check

`./check.sh` applies the patch to a fresh speech.cpp, writes a tiny made-up model and loads it both ways. It checks that
mapped weights equal copied ones, that the mapping is released, and that a file cut short is refused.

It passes on Linux arm64. This version of the patch has not been run with Drama 3 itself yet; the times below and the
samples in this repository come from the first version, which mapped the weights in the same way.

## Limits

- It affects weights on the CPU only, and does nothing on Windows.
- Speed depends on the disk when the model does not fit in memory. A 3-second clip took 34 seconds with the model
  already cached, and about 2.5 minutes soon after a cold start on a slow disk. Each run loads the model first, so a
  short clip costs more for each second of audio than a long one.
- The model file must not change while it is in use.
- It is made for the commit above (speech.cpp 0.20.0) and does not apply to 0.21.0. Since 0.20.2, speech.cpp maps the
  weights of ZONOS3-Small by itself, but Drama 3 still needs its whole file in memory there.

speech.cpp is under the MIT licence, a copy of which is in [`LICENSE`](LICENSE).
