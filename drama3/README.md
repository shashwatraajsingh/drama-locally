# Fish Audio Drama 3

Speaks a passage with [Drama 3](https://huggingface.co/fishaudio/drama-3) on your own machine, using
[speech.cpp](https://github.com/nyosegawa/speech.cpp) and its
[GGUF files](https://huggingface.co/sakasegawa/drama-3-GGUF). The first run downloads 20.8 GB.

## Run

**With about 24 GB of memory or more**, install speech.cpp once:

```sh
# macOS on Apple silicon, or Linux x86-64
curl -fsSL https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.sh | sh
```

```powershell
# Windows
irm https://raw.githubusercontent.com/nyosegawa/speech.cpp/main/install.ps1 | iex
```

Then open a new terminal and run:

```sh
uv run drama3_local.py
```

**With less memory**, on Linux, macOS or WSL:

```sh
uv run drama3_local.py --low-memory
```

This builds a [patched speech.cpp](../speech-cpp-low-memory/) that reads the model from disk as needed. It needs git,
CMake 3.20+ and a C++17 compiler, and a fast SSD makes a large difference.

The takes go to `drama3_out/`. Open `drama3_out/index.html` to listen. The script prints the time each take needed for
one second of audio. With `--low-memory`, reading the model ahead at the start is not part of that time.

## Options

| Option | Default | |
|---|---|---|
| `--text-file` | the built-in passage, plain and directed | your own text, with or without directions |
| `--voice` | `warm female narrator` | the voice described in words |
| `--seed` | 42 | another seed gives another voice and reading |
| `--model` | `drama-3` | a downloaded `.gguf`, or a larger type such as `drama-3:q8_0` |
| `--low-memory` | off | read the weights from disk, on the CPU |
| `--speech` | found on `PATH` | path of the speech.cpp program |
| `--out` | `drama3_out` | output folder |

## Directing the voice

- `[breathless, almost laughing]` before the words it applies to, in plain language
- `[laughs]`, `[sighs]`, `[short pause]` where the sound should happen
- `<emphasis>word</emphasis>`, and also `<soft>`, `<whisper>`, `<slow>` and `<fast>`, around specific words

## Audio

Both takes in [`audio/`](audio/) use seed 42 and are levelled to about the same loudness as the Phonon samples.

| File | Length | Text |
|---|---|---|
| `drama3_plain.wav` | 35 s | `plain.txt` |
| `drama3_directed.wav` | 60 s | `directed.txt` |

## What has been tested

The first version of `--low-memory` was tested on Linux x86-64, including the build. The patch has changed since, and
[its check](../speech-cpp-low-memory/#check) passes, but it has not been run with Drama 3 again. macOS, Windows, GPUs,
the speech.cpp installer and the script's automatic model download have not been tested.

## Licence

Built with Fish Audio. Drama 3 is under the
[Fish Audio Community License 1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE): commercial use is free
only below USD 500,000 in yearly revenue, and a hosted speech service for others needs a separate licence.
