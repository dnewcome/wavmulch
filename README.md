# wavmulch

A real-time MIDI-controlled granular synthesizer that analyzes a WAV corpus using spectral decomposition, discovers latent timbral features, and lets you sweep through them live with MIDI knobs.

## How it works

### Analysis (offline)

`analyze.py` processes a folder of WAV files in two stages:

**Grain slicing.** Each file is resampled to 44100 Hz, RMS-normalized, then sliced into overlapping 100ms windows with a 50% hop. A Hann window is applied to each grain for smooth playback. Near-silent grains (tails and gaps below an energy threshold) are discarded, so the library contains only musically active material.

**NMF decomposition.** Each grain is described by a 64-band mel spectrogram averaged over time, producing a feature vector that captures timbral character without regard to pitch or timing. These vectors are stacked into a matrix and factorized using Non-negative Matrix Factorization (NMF) into 8 learned spectral components. The result is a coordinate for every grain in an 8-dimensional timbral space — where each axis corresponds to a discovered sonic quality (low thud, sharp transient, metallic shimmer, etc.).

The grain audio buffers and their 8-dimensional coordinates are saved together in `grain_library.npz`.

### Synthesis (real-time)

`synth.py` loads the grain library and runs a granular playback engine:

**Grain selection.** When a MIDI note is held, grains are selected by finding the point(s) in the library closest to a target position in the 8-dimensional feature space. The 8 knobs on your controller move that target around, morphing the timbre in real time. A randomness control adds stochastic spread: at zero it always picks the nearest grain; as it increases, selection broadens into a probabilistic cloud across the whole library using softmax temperature weighting.

**Playback.** Selected grains are queued and mixed in the audio callback using overlap-add. Holding a note fires grains continuously at the configured rate; releasing it stops triggering.

## Drum samples

The included corpus in `adrift-kit/` consists of 9 percussion samples by **PandaFX**:

- Dark_Kick04.wav
- Future_Kick15.wav
- Future_Snare15.wav
- Liquid_Clap07.wav
- Liquid_Crash05.wav
- Liquid_Hat28.wav
- Liquid_Percussion02.wav
- Liquid_Snare19.wav
- Temple_Hat17.wav

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ is required (uses `X | Y` union type syntax).

## Running

**Step 1 — Build the grain library** (run once, or whenever you change the corpus):

```bash
python analyze.py adrift-kit/
```

This produces `grain_library.npz` and prints a summary of the 8 discovered components with their spectral centroids and dominant source files.

To use a different WAV folder or output path:

```bash
python analyze.py my_samples/ --output my_library.npz
```

**Step 2 — Start the synthesizer:**

```bash
python synth.py
```

On startup you will be prompted to select an audio output device and a MIDI input port. To skip the prompts, hardcode your selections in `config.yaml` under `audio.device` and `midi.port`.

**Test audio without MIDI:**

```bash
python synth.py --demo
```

Triggers one grain per second so you can verify audio output independently of MIDI.

**Discover available devices:**

```bash
python synth.py --list-audio
python synth.py --list-midi
```

## MIDI mapping

| Control | CC | Function |
|---|---|---|
| Knob 1–8 | CC 20–27 | NMF timbral components 0–7 |
| Mod wheel | CC 1 | Randomness (0 = deterministic, 1 = chaotic) |
| CC 2 | CC 2 | Grain rate (0.5–32 Hz) |
| Volume | CC 7 | Output volume |

Hold a note to trigger grains continuously. The knobs shape the timbre; the mod wheel adds unpredictability.

CC assignments can be remapped in `config.yaml`.

## Using your own samples

Point `analyze.py` at any folder of WAV files:

```bash
python analyze.py my_samples/ --output my_library.npz
python synth.py --library my_library.npz
```

Files are automatically resampled to 44100 Hz and level-matched, so mixed sources work fine.
