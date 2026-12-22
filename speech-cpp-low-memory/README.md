# speech.cpp low-memory patch

[speech.cpp](https://github.com/nyosegawa/speech.cpp) copies a whole model into memory. With this patch and the
environment variable `SPEECH_MMAP=1`, it maps CPU weights from the file instead, so a model larger than memory can run.
Drama 3 suits this because it uses only about 3B of its 35B parameters at each step.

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

## Limits

- It affects weights on the CPU only, and does nothing on Windows.
- Speed depends on the disk when the model does not fit in memory. A 3-second clip took 34 seconds with the model
  already cached, and about 2.5 minutes soon after a cold start on a slow disk.
- It was made for speech.cpp 0.20.0 and may not apply to other versions.

speech.cpp is under the MIT licence, a copy of which is in [`LICENSE`](LICENSE).
