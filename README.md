# drama-locally

A 20.8 GB speech model running on a 16 GB machine with no GPU.

[speech.cpp](https://github.com/nyosegawa/speech.cpp) copies a whole model into memory before it speaks, so
[Fish Audio Drama 3](https://huggingface.co/fishaudio/drama-3) does not fit in 16 GB. But Drama 3 uses only about 3B of
its 35B parameters at each step. [A small patch](speech-cpp-low-memory/) maps the weights from the file instead,
and the system reads in the parts that are needed.

```sh
cd drama3
uv run drama3_local.py --low-memory
```

This needs [uv](https://docs.astral.sh/uv/), git, CMake 3.20+, a C++17 compiler, and Linux, macOS or WSL. The first run
builds the patched speech.cpp and downloads the model.

| Folder | What it is |
|---|---|
| [`speech-cpp-low-memory/`](speech-cpp-low-memory/) | The patch, how it works, and a check that needs no model |
| [`drama3/`](drama3/) | Script and 2 samples for Drama 3, which you can direct with cues such as `[laughs]` |
| [`phonon/`](phonon/) | Script and 42 voice samples for Phonon 31M, a very small and fast English model, for comparison |

## Low-level design

![Low-level design in four parts: the steps of drama3_local.py, how the patched ModelFile maps or copies weights, how pages move between disk and memory while the model speaks, and which member owns the mapped file](docs/low-level-design.png)

To edit it, open [`docs/low-level-design.excalidraw`](docs/low-level-design.excalidraw) in
[Excalidraw](https://excalidraw.com). The [patch's page](speech-cpp-low-memory/#how-it-works) explains the same design in
words.

## How the two models compare

Both read the same passage on 4 cores of a 2.1 GHz Intel Xeon with 16 GB of memory and no GPU.

| | Drama 3 (Q4_K) | Phonon 31M |
|---|---|---|
| Download | 20.8 GB | about 110 MB |
| Time for one second of audio | about 7 seconds | about 0.13 seconds (7 to 8 times faster than real time) |
| Output | 44.1 kHz | 24 kHz |
| Voices | described in words, or cloned from a recording | 42 English catalog voices |

Drama 3 was reading part of its model from disk in that test, so it should be faster with more memory or a GPU. It was
measured with the first version of the patch. Both scripts print their speed, so you can measure your own machine.

## Model licences

- Phonon 31M English: Apache 2.0.
- Drama 3: Fish Audio Community License 1.0. Commercial use is free only below USD 500,000 in yearly revenue, and a
  hosted speech service for others needs a separate licence. Built with Fish Audio.

No model weights are stored in this repository.
