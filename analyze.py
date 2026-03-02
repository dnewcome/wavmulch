"""
analyze.py — Offline NMF spectral decomposition of WAV corpus.

Usage:
    python analyze.py <wav_directory> [--output grain_library.npz]
"""

import argparse
import sys
from pathlib import Path

import librosa
import numpy as np
from sklearn.decomposition import NMF


SAMPLE_RATE = 44100
GRAIN_DURATION_MS = 100
GRAIN_LEN = int(SAMPLE_RATE * GRAIN_DURATION_MS / 1000)  # 4410 samples
HOP_LEN = GRAIN_LEN // 2                                   # 50% overlap
TARGET_RMS = 0.1
N_COMPONENTS = 8
N_MELS = 64
ENERGY_THRESHOLD = 0.01  # minimum grain RMS; filters silent tails


def rms_normalize(audio: np.ndarray, target: float = TARGET_RMS) -> np.ndarray:
    rms = np.sqrt(np.mean(audio ** 2))
    if rms < 1e-8:
        return audio
    return audio * (target / rms)


def slice_grains(audio: np.ndarray, grain_len: int, hop_len: int) -> np.ndarray:
    """Return (n_grains, grain_len) array of Hann-windowed grains."""
    window = np.hanning(grain_len)
    starts = np.arange(0, len(audio) - grain_len + 1, hop_len)
    if len(starts) == 0:
        # File shorter than grain — pad and return single grain
        padded = np.zeros(grain_len)
        padded[:len(audio)] = audio
        return (padded * window)[np.newaxis, :]
    grains = np.stack([audio[s:s + grain_len] * window for s in starts])
    return grains


def grain_mel_feature(grain: np.ndarray, sr: int = SAMPLE_RATE, n_mels: int = N_MELS) -> np.ndarray:
    """Compute (n_mels,) mel spectrogram feature for a single grain."""
    mel = librosa.feature.melspectrogram(y=grain, sr=sr, n_mels=n_mels)
    return mel.mean(axis=1)  # average over time frames


def spectral_centroid_of_basis(basis_vector: np.ndarray, sr: int = SAMPLE_RATE, n_mels: int = N_MELS) -> float:
    """Approximate spectral centroid (Hz) of an NMF basis vector in mel-bin space."""
    mel_freqs = librosa.mel_frequencies(n_mels=n_mels, fmin=0.0, fmax=sr / 2)
    total = basis_vector.sum()
    if total < 1e-12:
        return 0.0
    return float(np.dot(basis_vector, mel_freqs) / total)


def analyze(wav_dir: str, output_path: str) -> None:
    wav_dir = Path(wav_dir)
    wav_files = sorted(wav_dir.glob("*.wav"))
    if not wav_files:
        print(f"No .wav files found in {wav_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(wav_files)} WAV files in {wav_dir}")

    all_grains = []
    all_sources = []  # index into wav_files per grain

    for file_idx, wav_path in enumerate(wav_files):
        print(f"  Loading {wav_path.name} ...", end=" ", flush=True)
        audio, _ = librosa.load(str(wav_path), sr=SAMPLE_RATE, mono=True)
        audio = rms_normalize(audio)

        grains = slice_grains(audio, GRAIN_LEN, HOP_LEN)

        # Drop near-silent grains (tails, gaps) — they contribute nothing musically
        rms = np.sqrt(np.mean(grains ** 2, axis=1))
        keep = rms >= ENERGY_THRESHOLD
        grains = grains[keep]
        n_dropped = (~keep).sum()
        print(f"{len(grains)} grains  ({n_dropped} silent dropped)")

        all_grains.append(grains)
        all_sources.extend([file_idx] * len(grains))

    grains_arr = np.concatenate(all_grains, axis=0)           # (n_grains, grain_len)
    sources_arr = np.array(all_sources, dtype=np.int32)        # (n_grains,)
    n_grains = len(grains_arr)
    print(f"\nTotal grains: {n_grains}")

    # --- Feature extraction ---
    print("Extracting mel spectrogram features ...", flush=True)
    V = np.stack([grain_mel_feature(g) for g in grains_arr])  # (n_grains, 64)

    # NMF requires non-negative input — mel spectrograms are non-negative by construction
    print(f"Running NMF (n_components={N_COMPONENTS}) ...", flush=True)
    model = NMF(
        n_components=N_COMPONENTS,
        init="nndsvda",
        random_state=42,
        max_iter=500,
    )
    H = model.fit_transform(V)   # (n_grains, 8) — per-grain activations
    W = model.components_        # (8, 64)     — spectral basis vectors

    # Normalize H to [0, 1] per component
    H_max = H.max(axis=0)                          # (8,)
    H_max = np.where(H_max < 1e-12, 1.0, H_max)   # avoid division by zero
    H_norm = H / H_max                              # (n_grains, 8)

    # --- Characterization printout ---
    print("\nLearned NMF components:")
    source_names = [p.name for p in wav_files]
    for k in range(N_COMPONENTS):
        centroid_hz = spectral_centroid_of_basis(W[k])
        # Find which source file contributes most grains with high activation on this component
        top_grain_idx = np.argsort(H[:, k])[-5:]  # top 5 grains
        top_sources = [source_names[sources_arr[i]] for i in top_grain_idx]
        dominant = max(set(top_sources), key=top_sources.count)
        print(f"  Component {k}: centroid={centroid_hz:.0f} Hz  dominant_source={dominant}")

    # --- Save ---
    np.savez(
        output_path,
        grains=grains_arr.astype(np.float32),
        features=H_norm.astype(np.float32),
        basis=W.astype(np.float32),
        sample_rate=np.int32(SAMPLE_RATE),
        grain_sources=sources_arr,
        H_max=H_max.astype(np.float32),
        source_names=np.array(source_names),
    )
    print(f"\nSaved grain library → {output_path}")
    print(f"  grains:   {grains_arr.shape}")
    print(f"  features: {H_norm.shape}")
    print(f"  basis:    {W.shape}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build grain library from WAV corpus via NMF.")
    parser.add_argument("wav_dir", help="Directory containing .wav files")
    parser.add_argument("--output", default="grain_library.npz", help="Output .npz path")
    args = parser.parse_args()
    analyze(args.wav_dir, args.output)


if __name__ == "__main__":
    main()
