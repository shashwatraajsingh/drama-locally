# drama-locally

Text-to-speech on your own machine, with two models reading the same passage so you can compare them.

| Folder | What it is |
|---|---|
| [`phonon/`](phonon/) | Script and 42 voice samples for Phonon 31M, a very small and fast English model |
| [`drama3/`](drama3/) | Script and 2 samples for Fish Audio Drama 3, a large model you can direct with cues such as `[laughs]` |
| [`speech-cpp-low-memory/`](speech-cpp-low-memory/) | The patch that lets Drama 3 run with less memory than its 20.8 GB file |

Both scripts run with [uv](https://docs.astral.sh/uv/), which installs what they need.

## How they compared

Measured on 4 cores of a 2.1 GHz Intel Xeon with 16 GB of memory and no GPU.

| | Phonon 31M | Drama 3 (Q4_K) |
|---|---|---|
| Download | about 110 MB | 20.8 GB |
| Speed | 7 to 8 times faster than real time | about 7 seconds per second of audio |
| Output | 24 kHz | 44.1 kHz |
| Voices | 42 English catalog voices | described in words, or cloned from a recording |

Drama 3 was reading part of its model from disk in that test, so it should be faster with more memory or a GPU.

## Model licences

- Phonon 31M English: Apache 2.0.
- Drama 3: Fish Audio Community License 1.0. Commercial use is free only below USD 500,000 in yearly revenue, and a
  hosted speech service for others needs a separate licence. Built with Fish Audio.

No model weights are stored in this repository.
