![drama-locally: a 20.8 GB model on 16 GB of RAM with no GPU](docs/banner.png)

[**Quickstart**](#quickstart) |
[**How it works**](#how-it-works) |
[**Benchmarks**](#benchmarks) |
[**Configurations**](#configurations) |
[**Design**](#low-level-design) |
[**FAQ**](#faq)

**drama-locally** runs [Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3), a **35B-parameter** speech model
in a **20.8 GB** file, on a machine with **16 GB of RAM and no GPU**. No PyTorch, no CUDA and no cloud: one Python
script and a small patch to a C++ engine.

![Model: 20.8 GB](https://img.shields.io/badge/model-20.8_GB-e8683a)
![RAM: 16 GB](https://img.shields.io/badge/RAM-16_GB-4b423a)
![GPU: none](https://img.shields.io/badge/GPU-none-4b423a)
![PyTorch: not needed](https://img.shields.io/badge/PyTorch-not_needed-4b423a)
![Engine: C++17](https://img.shields.io/badge/engine-C%2B%2B17-00599c?logo=cplusplus)

## Updates

**[2027/01]** Patch v2: the mapped file is released with the model, copied models get their own memory, and the script
prints its speed. Added [a check](speech-cpp-low-memory/#check) that needs no model download.

**[2026/12]** First version: Drama 3 speaks on 16 GB of RAM.

## Quickstart

You need [uv](https://docs.astral.sh/uv/), git, CMake 3.20+, a C++17 compiler, and Linux, macOS or WSL.

```sh
git clone https://github.com/shashwatraajsingh/drama-locally
cd drama-locally/drama3
uv run drama3_local.py --low-memory
```

The first run builds the patched engine and downloads the model. Then open `drama3_out/index.html` to listen.

Direct the voice with your own words:

```text
[breathless, almost laughing] You're not going to believe this.
[laughs] It works. It <emphasis>actually</emphasis> works!
```

```sh
uv run drama3_local.py --low-memory --text-file mine.txt --voice "deep, low male voice"
```

## How it works

[speech.cpp](https://github.com/nyosegawa/speech.cpp) copies a whole model into memory before it speaks, so a 20.8 GB
model does not fit in 16 GB. Two facts get around that:

1. **Drama 3 is a mixture of experts.** It uses only about 3B of its 35B parameters at each step.
2. **The file is already on disk.** [The patch](speech-cpp-low-memory/) maps the weights from it with `mmap` instead of
   copying them, so the system reads in the parts a step touches and drops the ones it does not need.

The weights themselves do not change, only where they are read from.

## Benchmarks

Both models read the same passage on 4 cores of a 2.1 GHz Intel Xeon with 16 GB of memory and no GPU.

| | Drama 3 (Q4_K) | Phonon 31M |
|---|---|---|
| Parameters | 35B, about 3B active | 31M |
| Download | **20.8 GB** | about 110 MB |
| Time for one second of audio | about 7 seconds | about 0.13 seconds |
| Output | 44.1 kHz | 24 kHz |
| Voices | described in words, or cloned from a recording | 42 English catalog voices |

Drama 3 was measured with the first version of the patch, and was reading part of the model from disk, so more memory or
a GPU should make it faster. Both scripts print their speed, so you can measure your own machine.

## Samples

Clone the repository and open these pages to listen:

- [`drama3/audio/index.html`](drama3/audio/): the passage read plainly, and with directions such as `[laughs]`
- [`phonon/audio/index.html`](phonon/audio/): the same passage in 42 voices

## Configurations

| Option | Default | |
|---|---|---|
| `--low-memory` | off | read the weights from disk as needed, on the CPU |
| `--text-file` | the built-in passage | your own text, with or without directions |
| `--voice` | `warm female narrator` | the voice described in words |
| `--seed` | 42 | another seed gives another voice and reading |
| `--model` | `drama-3` | a downloaded `.gguf`, or a larger type such as `drama-3:q8_0` |

The rest are in [`drama3/`](drama3/). For a tiny model that speaks faster than real time, see [`phonon/`](phonon/).

## Low-level design

![Low-level design in four parts: the steps of drama3_local.py, how the patched ModelFile maps or copies weights, how pages move between disk and memory while the model speaks, and which member owns the mapped file](docs/low-level-design.png)

To edit it, open [`docs/low-level-design.excalidraw`](docs/low-level-design.excalidraw) in
[Excalidraw](https://excalidraw.com).

## FAQ

**Is it fast?**
No. It takes about 7 seconds for each second of audio, and a cold start on a slow disk takes longer. It makes the model
possible on a small machine, not quick.

**Isn't `mmap` an old idea?**
Yes. llama.cpp has loaded models this way for years. speech.cpp did not do it for Drama 3, and this patch adds it.

**How is this different from AirLLM?**
[AirLLM](https://github.com/lyogavin/airllm) splits language models into layers and streams them through a small GPU.
This runs a speech model on the CPU, keeps the file whole, and leaves it to the system to decide what stays in memory.

**Is the model compressed?**
It is the 4-bit file (Q4_K) that speech.cpp offers by default. The patch does not compress it further.

**Does it work on a Mac?**
It is written to, but has only been tested on Linux. On a Mac, `--low-memory` uses the CPU, not the GPU.

**Does it work with the newest speech.cpp?**
The patch is for the commit it pins (0.20.0), which the script fetches for you. It does not apply to 0.21.0.

## Acknowledgements

Built on [speech.cpp](https://github.com/nyosegawa/speech.cpp) and [ggml](https://github.com/ggml-org/ggml), with
[Drama 3](https://huggingface.co/fishaudio/drama-3) by Fish Audio and
[Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) by Gradium. The layout of this page follows AirLLM's.

## Model licences

- **Drama 3:** Fish Audio Community License 1.0. Commercial use is free only below USD 500,000 in yearly revenue, and a
  hosted speech service for others needs a separate licence. Built with Fish Audio.
- **Phonon 31M English:** Apache 2.0.

No model weights are stored in this repository.
