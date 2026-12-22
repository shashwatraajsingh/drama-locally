# /// script
# requires-python = ">=3.9"
# dependencies = ["ptts==0.10.0", "numpy"]
# ///
"""Render the same passage with Phonon 31M for comparison with ElevenLabs. CPU only.

  uv run phonon_compare.py                          every English catalog voice, one take each
  uv run phonon_compare.py --voice Easton --takes 5 several takes of one voice
  uv run phonon_compare.py --text-file mine.txt     your own text

Open phonon_out/index.html to listen. Paste phonon_out/script.txt into ElevenLabs.
"""
import argparse, html, re, time, wave
from pathlib import Path

import numpy as np
import ptts

TEXT = """The call came at 6:45 in the morning, and nobody was ready for it. \
"You're not going to believe this," she said, almost laughing. "It works. It actually works!"

I sat down. For three years, we had been told it was impossible: too slow, too expensive, too strange. \
And now? Now it was running on a second-hand laptop, on a kitchen table, for less than $40.

So, what do you do when the thing you were chasing finally stops running? \
Honestly, I don't know. But I made some coffee, opened the window, and listened."""

SEED = 4242424242424242  # the runtime's default


def level(pcm):
    """Match loudness between files, because the louder clip tends to win a listening test."""
    pcm = np.asarray(pcm, dtype=np.float32)
    voiced = pcm[np.abs(pcm) > 0.01]
    if not voiced.size:
        return pcm
    gain = 0.1 / float(np.sqrt(np.mean(voiced ** 2)))
    return pcm * min(gain, 0.97 / float(np.max(np.abs(pcm))))


def write_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--voice", action="append", help="voice name; repeat for more")
    p.add_argument("--takes", type=int, default=1, help="takes per voice, each with a new seed")
    p.add_argument("--temperature", type=float, default=0.3, help="0.3 is the runtime default")
    p.add_argument("--quant", default=None, help="q8 is faster; the default is full precision")
    p.add_argument("--text-file", type=Path)
    p.add_argument("--out", type=Path, default=Path("phonon_out"))
    a = p.parse_args()

    text = a.text_file.read_text(encoding="utf-8").strip() if a.text_file else TEXT
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "script.txt").write_text(text, encoding="utf-8")

    voices = a.voice or sorted({
        v["name"] for v in ptts.catalog_voices()
        if v.get("name") and (v.get("language") or "").lower().startswith("en")
    })
    if not voices:
        raise SystemExit("No English voices found in the catalog. Pass one with --voice Easton")

    print("Loading Phonon 31M (downloads on the first run)...")
    try:
        tts = ptts.TTS("hf://gradium/phonon-31m-en", device="cpu", lang="en", quant=a.quant)
    except Exception as e:
        if a.quant:
            raise
        print(f"Full precision failed ({e}); using q8.")
        tts = ptts.TTS("hf://gradium/phonon-31m-en", device="cpu", lang="en", quant="q8")
    print(f"Weights: {tts.quant}, voices to render: {len(voices)}")

    rows = []
    for voice in voices:
        for take in range(1, a.takes + 1):
            try:
                t = time.perf_counter()
                pcm = tts.synth(text, voice=voice, temperature=a.temperature, seed=SEED + take - 1)
                spent = time.perf_counter() - t
            except Exception as e:
                print(f"  {voice}: skipped ({e})")
                continue
            secs = len(pcm) / tts.sample_rate
            name = re.sub(r"[^\w-]+", "_", voice) + f"_take{take}.wav"
            write_wav(a.out / name, level(pcm), tts.sample_rate)
            print(f"  {name}: {secs:.1f}s of audio, {secs / spent:.1f}x real time")
            rows.append(f"<p><b>{html.escape(voice)}</b>, take {take}<br>"
                        f"<audio controls preload='none' src='{name}'></audio></p>")
    if not rows:
        raise SystemExit("Nothing was rendered.")
    (a.out / "index.html").write_text(
        "<!doctype html><meta charset='utf-8'><title>Phonon 31M takes</title>"
        "<body style='font:16px system-ui;max-width:42rem;margin:2rem auto;padding:0 1rem'>"
        f"<h1>Phonon 31M takes</h1><p style='white-space:pre-wrap'>{html.escape(text)}</p>"
        + "".join(rows), encoding="utf-8")
    print(f"Done. Open {(a.out / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
