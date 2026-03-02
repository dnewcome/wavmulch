"""
synth.py — Real-time MIDI-controlled granular synthesizer.

Usage:
    python synth.py                          # run with MIDI
    python synth.py --demo                   # audio test (no MIDI)
    python synth.py --list-midi              # show available MIDI ports
    python synth.py --list-audio             # show available audio devices
    python synth.py --library custom.npz     # custom grain library
    python synth.py --config custom.yaml     # custom config
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import mido
import numpy as np
import sounddevice as sd
import yaml


# ---------------------------------------------------------------------------
# GrainEngine
# ---------------------------------------------------------------------------

class GrainEngine:
    """Loads grain library and drives the real-time audio callback."""

    def __init__(self, library_path: str, config: dict) -> None:
        data = np.load(library_path, allow_pickle=True)
        self.grains: np.ndarray = data["grains"].astype(np.float32)   # (n, grain_len)
        self.features: np.ndarray = data["features"].astype(np.float32)  # (n, 8)
        self.sample_rate: int = int(data["sample_rate"])
        self.n_grains, self.grain_len = self.grains.shape
        self.n_components = self.features.shape[1]

        synth_cfg = config.get("synth", {})
        self.volume: float = float(synth_cfg.get("volume_default", 0.7))
        self.grain_rate_hz: float = float(synth_cfg.get("grain_rate_default", 8.0))
        self.max_active_grains: int = int(synth_cfg.get("max_active_grains", 32))

        # Start at the feature centroid so default selection lands on audible grains
        self.target_features: np.ndarray = self.features.mean(axis=0).astype(np.float32)
        self.randomness: float = 0.0

        # Each active grain: [audio_array, read_position]
        self._active: list = []
        self._lock = threading.Lock()
        self._grain_count: int = 0

    # ------------------------------------------------------------------
    # Grain selection
    # ------------------------------------------------------------------

    def _select_grain_idx(self) -> int:
        distances = np.linalg.norm(self.features - self.target_features, axis=1)

        if self.randomness < 0.001:
            return int(np.argmin(distances))

        temperature = self.randomness * 3.0
        logits = -distances / temperature
        # Stable softmax
        logits -= logits.max()
        weights = np.exp(logits)
        weights /= weights.sum()
        return int(np.random.choice(self.n_grains, p=weights))

    # ------------------------------------------------------------------
    # Grain triggering
    # ------------------------------------------------------------------

    def trigger_grain(self) -> None:
        idx = self._select_grain_idx()
        grain = self.grains[idx].copy()
        with self._lock:
            if len(self._active) < self.max_active_grains:
                self._active.append([grain, 0])
                self._grain_count += 1
                if self._grain_count % 10 == 0:
                    print(f"  [grains triggered: {self._grain_count}]", flush=True)

    # ------------------------------------------------------------------
    # Audio callback (sounddevice RT thread)
    # ------------------------------------------------------------------

    def audio_callback(self, outdata: np.ndarray, frames: int,
                       time_info, status) -> None:
        if status:
            print(f"[audio] {status}", file=sys.stderr)

        out = np.zeros(frames, dtype=np.float32)

        with self._lock:
            still_active = []
            for grain_entry in self._active:
                audio, pos = grain_entry
                remaining = len(audio) - pos
                if remaining <= 0:
                    continue
                chunk_len = min(frames, remaining)
                out[:chunk_len] += audio[pos:pos + chunk_len]
                grain_entry[1] = pos + chunk_len
                if grain_entry[1] < len(audio):
                    still_active.append(grain_entry)
            self._active = still_active

        out = np.clip(out * self.volume, -1.0, 1.0)
        outdata[:, 0] = out

    # ------------------------------------------------------------------
    # Parameter setters (called from MIDI thread)
    # ------------------------------------------------------------------

    def set_feature(self, component_idx: int, value: float) -> None:
        """value in [0, 1]"""
        self.target_features[component_idx] = np.clip(value, 0.0, 1.0)

    def set_randomness(self, value: float) -> None:
        """value in [0, 1]"""
        self.randomness = float(np.clip(value, 0.0, 1.0))

    def set_grain_rate(self, value: float) -> None:
        """value in [0, 1] mapped to [0.5, 32] Hz"""
        self.grain_rate_hz = float(0.5 + value * 31.5)

    def set_volume(self, value: float) -> None:
        """value in [0, 1]"""
        self.volume = float(np.clip(value, 0.0, 1.0))


# ---------------------------------------------------------------------------
# GrainNote — per-held-note grain trigger thread
# ---------------------------------------------------------------------------

class GrainNote:
    """Fires trigger_grain() at grain_rate_hz while a MIDI note is held."""

    def __init__(self, engine: GrainEngine) -> None:
        self.engine = engine
        self._alive = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        self.engine.trigger_grain()
        last_trigger = time.monotonic()

        while self._alive:
            now = time.monotonic()
            interval = 1.0 / max(self.engine.grain_rate_hz, 0.01)
            if now - last_trigger >= interval:
                self.engine.trigger_grain()
                last_trigger = now
            time.sleep(0.005)  # 5 ms poll

    def release(self) -> None:
        self._alive = False


# ---------------------------------------------------------------------------
# MidiController
# ---------------------------------------------------------------------------

class MidiController:
    """Reads MIDI input and dispatches to GrainEngine."""

    def __init__(self, engine: GrainEngine, config: dict) -> None:
        self.engine = engine
        midi_cfg = config.get("midi", {})

        self.cc_features: list = midi_cfg.get("cc_features", [20, 21, 22, 23, 24, 25, 26, 27])
        self.cc_randomness: int = int(midi_cfg.get("cc_randomness", 1))
        self.cc_grain_rate: int = int(midi_cfg.get("cc_grain_rate", 2))
        self.cc_volume: int = int(midi_cfg.get("cc_volume", 7))

        self._cc_to_feature = {cc: idx for idx, cc in enumerate(self.cc_features)}
        self._notes: dict = {}  # note_number → GrainNote
        self._port_name: str | None = midi_cfg.get("port")

    def run(self) -> None:
        """Blocking MIDI read loop — call from main thread."""
        port_name = self._port_name
        available = mido.get_input_names()

        if not available:
            print("No MIDI input ports found. Run with --demo or connect a device.")
            return

        if port_name is None:
            if len(available) == 1:
                port_name = available[0]
                print(f"MIDI: using '{port_name}'")
            else:
                print("Available MIDI input ports:")
                for i, name in enumerate(available):
                    print(f"  [{i}] {name}")
                while True:
                    try:
                        choice = input(f"Select port [0-{len(available)-1}]: ").strip()
                        port_name = available[int(choice)]
                        break
                    except (ValueError, IndexError):
                        print("  Invalid selection, try again.")
        elif port_name not in available:
            print(f"MIDI port '{port_name}' not found. Available: {available}")
            return

        print(f"Listening on MIDI port: {port_name}")
        print("  CC 20-27 → NMF features 0-7")
        print(f"  CC {self.cc_randomness} → randomness")
        print(f"  CC {self.cc_grain_rate} → grain rate")
        print(f"  CC {self.cc_volume} → volume")

        with mido.open_input(port_name) as port:
            for msg in port:
                self._dispatch(msg)

    def _dispatch(self, msg) -> None:
        if msg.type == "note_on" and msg.velocity > 0:
            note = GrainNote(self.engine)
            self._notes[msg.note] = note

        elif msg.type in ("note_off", "note_on") and msg.velocity == 0:
            note = self._notes.pop(msg.note, None)
            if note:
                note.release()

        elif msg.type == "control_change":
            val = msg.value / 127.0  # normalize to [0, 1]
            cc = msg.control

            if cc in self._cc_to_feature:
                self.engine.set_feature(self._cc_to_feature[cc], val)
            elif cc == self.cc_randomness:
                self.engine.set_randomness(val)
            elif cc == self.cc_grain_rate:
                self.engine.set_grain_rate(val)
            elif cc == self.cc_volume:
                self.engine.set_volume(val)


# ---------------------------------------------------------------------------
# Demo mode
# ---------------------------------------------------------------------------

def select_audio_device() -> int | None:
    """Prompt user to pick an output device. Returns device index or None for default."""
    all_devices = sd.query_devices()
    output_devices = [
        (i, d) for i, d in enumerate(all_devices) if d["max_output_channels"] > 0
    ]
    if not output_devices:
        print("No audio output devices found.")
        return None
    if len(output_devices) == 1:
        idx, d = output_devices[0]
        print(f"Audio: using '{d['name']}'")
        return idx
    print("Available audio output devices:")
    for n, (i, d) in enumerate(output_devices):
        print(f"  [{n}] {d['name']}")
    while True:
        try:
            choice = input(f"Select device [0-{len(output_devices)-1}]: ").strip()
            return output_devices[int(choice)][0]
        except (ValueError, IndexError):
            print("  Invalid selection, try again.")


def run_demo(engine: GrainEngine) -> None:
    """Trigger grains once per second without MIDI for audio pipeline testing."""
    print("Demo mode: triggering one grain per second. Press Ctrl+C to stop.")
    try:
        while True:
            engine.trigger_grain()
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Granular synthesizer with MIDI control.")
    parser.add_argument("--library", default="grain_library.npz",
                        help="Path to grain_library.npz (built by analyze.py)")
    parser.add_argument("--config", default="config.yaml",
                        help="Path to config.yaml")
    parser.add_argument("--demo", action="store_true",
                        help="Trigger grains once/sec without MIDI (audio test)")
    parser.add_argument("--list-midi", action="store_true",
                        help="List available MIDI input ports and exit")
    parser.add_argument("--list-audio", action="store_true",
                        help="List available audio devices and exit")
    args = parser.parse_args()

    if args.list_midi:
        ports = mido.get_input_names()
        if ports:
            print("Available MIDI input ports:")
            for p in ports:
                print(f"  {p}")
        else:
            print("No MIDI input ports found.")
        return

    if args.list_audio:
        print(sd.query_devices())
        return

    # Load config
    config_path = Path(args.config)
    if config_path.exists():
        config = load_config(str(config_path))
    else:
        print(f"Config not found at {config_path}, using defaults.")
        config = {}

    audio_cfg = config.get("audio", {})
    sample_rate = int(audio_cfg.get("sample_rate", 44100))
    block_size = int(audio_cfg.get("block_size", 512))
    device = audio_cfg.get("device", None)
    if device is None:
        device = select_audio_device()

    # Load grain library
    library_path = Path(args.library)
    if not library_path.exists():
        print(f"Grain library not found: {library_path}")
        print("Run:  python analyze.py <wav_dir>  first.")
        sys.exit(1)

    engine = GrainEngine(str(library_path), config)
    print(f"Loaded grain library: {library_path}")
    print(f"  {engine.n_grains} grains  |  {engine.n_components} NMF components  |  grain_len={engine.grain_len}")

    # Open audio stream
    stream = sd.OutputStream(
        samplerate=sample_rate,
        blocksize=block_size,
        device=device,
        channels=1,
        dtype="float32",
        callback=engine.audio_callback,
    )

    with stream:
        print(f"Audio stream open: {sample_rate} Hz, block_size={block_size}")
        if args.demo:
            run_demo(engine)
        else:
            ctrl = MidiController(engine, config)
            try:
                ctrl.run()
            except KeyboardInterrupt:
                pass

    print("Bye.")


if __name__ == "__main__":
    main()
