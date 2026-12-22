# Phonon 31M

Renders one passage with [Phonon 31M](https://huggingface.co/gradium/phonon-31m-en) on the CPU, for a listening
comparison with ElevenLabs or another service.

## Run

```sh
uv run phonon_compare.py                           # every English catalog voice, one take each
uv run phonon_compare.py --voice Easton --takes 5  # several takes of one voice
uv run phonon_compare.py --text-file mine.txt      # your own text
```

The takes go to `phonon_out/`. Open `phonon_out/index.html` to listen, and paste `phonon_out/script.txt` into the
service you are comparing with.

| Option | Default | |
|---|---|---|
| `--voice` | every English voice | repeat it for more voices |
| `--takes` | 1 | takes per voice, each with a new seed |
| `--temperature` | 0.3 | the runtime's default |
| `--quant` | full precision | `q8` is faster |
| `--out` | `phonon_out` | output folder |

The script matches loudness between files, because the louder clip tends to win a listening test. Level the other
service's audio too before you compare.

## Audio

[`audio/`](audio/) holds one take of each of the 42 voices, as 24 kHz WAV. Clone the repository and open
`audio/index.html` to play them; `audio/script.txt` is the passage.
