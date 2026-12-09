"""Original sunset-funk loop, composed and synthesised from scratch in NumPy.

No recordings, samples, pretrained music generator or borrowed song material.
The composition and synthesis code were developed with Codex (OpenAI).

Install numpy and imageio-ffmpeg, then run this file with Python.
Output defaults to ./sunset-funk-output; change it with --output-dir.
This portable copy changes only output-path setup from the production script.
"""
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import wave

import numpy as np

parser = argparse.ArgumentParser(description="Render the original Sunset Pedal instrumental.")
parser.add_argument("--output-dir", type=Path, default=Path.cwd() / "sunset-funk-output")
QUESTION = parser.parse_args().output_dir.resolve()
AUDIO = QUESTION / "audio"
ASSETS = QUESTION / "site" / "assets"
FS = 44100
BPM = 104
BARS = 16
BEAT = 60 / BPM
SECONDS = BARS * 4 * BEAT
N = round(SECONDS * FS)
SEED = 20261209
rng = np.random.default_rng(SEED)
buses = {name: np.zeros((N, 2), dtype=np.float64)
         for name in ("drums", "bass", "keys", "clav", "melody")}
events = []


def midi(note):
    return 440 * 2 ** ((note - 69) / 12)


def smooth_env(duration, attack=0.003, release=0.025, decay=3.3):
    length = max(8, round(duration * FS))
    t = np.arange(length) / FS
    env = np.exp(-decay * t / max(duration, 0.01))
    a = min(length // 3, max(2, round(attack * FS)))
    r = min(length // 2, max(2, round(release * FS)))
    env[:a] *= np.sin(np.linspace(0, math.pi / 2, a)) ** 2
    env[-r:] *= np.cos(np.linspace(0, math.pi / 2, r)) ** 2
    return t, env


def tone_filter(signal, low=0, high=18000):
    # Frequency-domain shaping with smooth edges, using only generated signals.
    length = len(signal)
    size = 1 << max(5, (length - 1).bit_length())
    f = np.fft.rfftfreq(size, 1 / FS)
    gain = 1 / np.sqrt(1 + (f / high) ** 8)
    if low:
        gain *= 1 / np.sqrt(1 + (low / np.maximum(f, 1e-9)) ** 8)
    gain[0] = 0
    return np.fft.irfft(np.fft.rfft(signal, size) * gain, size)[:length]


def place(bus, signal, beat, level=1, pan=0):
    """Circular placement keeps tails crossing the loop boundary intact."""
    start = round(beat * BEAT * FS) % N
    signal = np.asarray(signal, dtype=np.float64) * level
    angle = (pan + 1) * math.pi / 4
    stereo = signal[:, None] * np.array([math.cos(angle), math.sin(angle)])
    first = min(len(signal), N - start)
    buses[bus][start:start + first] += stereo[:first]
    remaining = len(signal) - first
    if remaining:
        buses[bus][:remaining] += stereo[first:]


def kick():
    t, env = smooth_env(0.43, attack=0.0008, release=0.02, decay=6)
    # Integrating a falling frequency gives a round drum pitch transient.
    phase = 2 * math.pi * (45 * t + 100 * 0.018 * (1 - np.exp(-t / 0.018)))
    body = np.sin(phase) * env
    click = rng.normal(0, 1, len(t)) * np.exp(-t / 0.0025) * 0.07
    return np.tanh(1.15 * (body + click))


def snare(ghost=False):
    t, env = smooth_env(0.24, attack=0.001, release=0.025, decay=7)
    noise = tone_filter(rng.normal(0, 1, len(t)), 900, 8200)
    noise /= max(np.std(noise), 1e-8)
    shell = np.sin(2 * math.pi * 185 * t) * np.exp(-t / 0.045)
    overtone = 0.35 * np.sin(2 * math.pi * 325 * t) * np.exp(-t / 0.026)
    crack = noise * env * (0.35 if ghost else 0.48)
    return np.tanh(crack + (shell + overtone) * (0.24 if ghost else 0.31))


def hat(open_hat=False):
    duration = 0.25 if open_hat else 0.075
    t, env = smooth_env(duration, attack=0.0007, release=0.012, decay=4.8)
    metallic = np.zeros_like(t)
    for freq in (4110, 5360, 6370, 7930, 10130):
        phase = rng.uniform(0, 2 * math.pi)
        metallic += np.sin(2 * math.pi * freq * t + phase)
    noise = tone_filter(rng.normal(0, 1, len(t)), 4700, 13000)
    signal = tone_filter(metallic * 0.065 + noise * 0.35, 4800, 11800)
    return signal * env


def clap():
    t, env = smooth_env(0.16, attack=0.001, release=0.015, decay=5)
    noise = tone_filter(rng.normal(0, 1, len(t)), 1300, 6200)
    bursts = sum(np.where(t >= delay, np.exp(-np.maximum(t - delay, 0) / 0.009), 0)
                 for delay in (0, 0.011, 0.023))
    return noise * (bursts * 0.18 + env * 0.15)


def bass(note, duration, pop=False):
    t, env = smooth_env(duration, attack=0.0025, release=0.028, decay=2.9)
    f = midi(note)
    signal = np.zeros_like(t)
    for harmonic in range(1, 17):
        amplitude = harmonic ** (-1.35 if pop else -1.62)
        amplitude *= 0.8 if harmonic % 2 == 0 else 1
        decay = np.exp(-t * (1.8 + harmonic * (1.5 if pop else 2.0)))
        signal += amplitude * np.sin(2 * math.pi * f * harmonic * t) * decay
    pick = tone_filter(rng.normal(0, 1, len(t)), 900, 3800) * np.exp(-t / 0.006)
    signal = np.tanh((signal + pick * 0.07) * 1.2)
    return signal * env


def electric_piano(note, duration=1.35):
    t, env = smooth_env(duration, attack=0.006, release=0.12, decay=3.4)
    f = midi(note)
    modulation = 1.45 * np.sin(2 * math.pi * f * 2.003 * t) * np.exp(-t * 7)
    body = np.sin(2 * math.pi * f * t + modulation)
    tine = np.sin(2 * math.pi * f * 3.997 * t) * np.exp(-t * 9)
    return (body * 0.72 + tine * 0.15) * env


def muted_clav(note):
    t, env = smooth_env(0.17, attack=0.0015, release=0.02, decay=4.0)
    f = midi(note)
    signal = np.zeros_like(t)
    for harmonic in range(1, 12):
        signal += (harmonic ** -1.3) * np.sin(2 * math.pi * f * harmonic * t + harmonic * 0.21) * np.exp(-t * harmonic * 7)
    return np.tanh(signal * 1.4) * env


def soft_lead(note, duration):
    t, env = smooth_env(duration, attack=0.015, release=0.065, decay=1.6)
    f = midi(note)
    vibrato = 0.006 * np.sin(2 * math.pi * 4.7 * t) * np.minimum(t / 0.1, 1)
    # Frequency variation is integrated to keep the phase smooth.
    phase = 2 * math.pi * np.cumsum(f * (1 + vibrato)) / FS
    return (np.sin(phase) + 0.15 * np.sin(phase * 2) + 0.045 * np.sin(phase * 3)) * env


def sixteenth(bar, step, human=0):
    # Mild sixteenth-note swing; deterministic millisecond humanisation.
    return bar * 4 + step / 4 + (0.026 if step % 2 else 0) + human


kick_sound = kick()
snare_sound, ghost_sound, clap_sound = snare(), snare(True), clap()
closed_hat, open_hat = hat(), hat(True)
chords = [
    {"name": "Dm9", "root": 38, "seventh": 10, "notes": [53, 57, 60, 64]},
    {"name": "G13", "root": 31, "seventh": 10, "notes": [53, 57, 59, 64]},
    {"name": "Fmaj9", "root": 29, "seventh": 11, "notes": [57, 60, 64, 67]},
    {"name": "A9sus4", "root": 33, "seventh": 10, "notes": [55, 59, 62, 64]},
]

for bar in range(BARS):
    chord = chords[(bar // 2) % 4]
    root = chord["root"]
    kick_steps = [0, 6, 8, 11] if bar % 2 == 0 else [0, 5, 8, 14]
    if bar in (7, 15):
        kick_steps = [0, 6, 8, 14]
    for step in kick_steps:
        place("drums", kick_sound, sixteenth(bar, step), 0.79 if step in (0, 8) else 0.60)
    for step in (4, 12):
        place("drums", snare_sound, sixteenth(bar, step, 0.009), 0.61)
        place("drums", clap_sound, sixteenth(bar, step, 0.017), 0.22, 0.08)
    ghost_steps = [3, 10] if bar % 2 == 0 else [7, 15]
    if bar in (7, 15):
        ghost_steps = [3, 10, 14, 15]
    for step in ghost_steps:
        place("drums", ghost_sound, sixteenth(bar, step, 0.008), 0.12, -0.04)
    for step in range(16):
        is_open = step == 14 and bar % 4 == 3
        velocity = (0.19 if step % 2 == 0 else 0.115) * rng.uniform(0.87, 1.09)
        place("drums", open_hat if is_open else closed_hat,
              sixteenth(bar, step, rng.uniform(-0.002, 0.002)), velocity, -0.23)

    # Original syncopated bass figures; occasional octave pops and muted pickups.
    pattern = [(0, 0, .57, .53), (3, 12, .20, .30), (5, 0, .29, .42),
               (6, 7, .24, .34), (8, 0, .44, .51), (10, 12, .21, .36),
               (13, chord["seventh"], .20, .30), (14, 12, .23, .39)]
    if bar % 2:
        pattern = [(0, 0, .52, .53), (2, 0, .18, .25), (5, 7, .24, .34),
                   (7, 12, .20, .36), (8, 0, .43, .50), (11, chord["seventh"], .18, .30),
                   (14, 7, .23, .32), (15, 12, .18, .29)]
    for step, interval, length_beats, level in pattern:
        place("bass", bass(root + interval, length_beats * BEAT + .03, pop=interval == 12),
              sixteenth(bar, step, 0.004), level)
        events.append({"bar": bar + 1, "step": step, "midi_note": root + interval})

    for beat_offset, level in ((0.0, 0.083), (2.5, 0.057)):
        for index, note in enumerate(chord["notes"]):
            place("keys", electric_piano(note), bar * 4 + beat_offset + index * .007,
                  level, (index - 1.5) * .17)
    # Bright but short offbeat chord scratches, leaving room for the bass.
    for step in (2, 6, 10, 14):
        if (bar + step) % 5 == 0:
            continue
        for index, note in enumerate(chord["notes"][1:]):
            place("clav", muted_clav(note + 12), sixteenth(bar, step, index * .006),
                  0.078 if step in (6, 14) else 0.063, .36 if bar % 2 else -.34)

    if bar in (3, 11):
        motif = [(1.75, 74, .35), (2.5, 72, .36), (3.25, 69, .45)]
    elif bar in (7, 15):
        motif = [(1.5, 71, .32), (2.25, 69, .35), (3.0, 67, .3), (3.5, 64, .42)]
    else:
        motif = []
    for offset, note, length in motif:
        place("melody", soft_lead(note, length * BEAT + .09), bar * 4 + offset,
              .105, .15)

# A small circular room and cross-channel echo, not a large wash over the groove.
for name in ("keys", "clav", "melody"):
    dry = buses[name].copy()
    buses[name] += np.roll(dry[:, ::-1], round(.037 * FS), axis=0) * .10
    buses[name] += np.roll(dry, round(.061 * FS), axis=0) * .075
    if name == "melody":
        buses[name] += np.roll(dry[:, ::-1], round(.75 * BEAT * FS), axis=0) * .18

mix = sum(buses.values())
# Circular high-pass/smooth high shelf preserve the loop and remove DC/rumble.
frequencies = np.fft.rfftfreq(N, 1 / FS)
gain = (frequencies ** 2 / (frequencies ** 2 + 24 ** 2)) / np.sqrt(1 + (frequencies / 14500) ** 6)
mix = np.fft.irfft(np.fft.rfft(mix, axis=0) * gain[:, None], n=N, axis=0)
mix = np.tanh(mix * 1.13)
mix *= .88 / max(float(np.max(np.abs(mix))), 1e-9)
pcm = np.rint(mix * 32767).astype('<i2')
AUDIO.mkdir(parents=True, exist_ok=True)
ASSETS.mkdir(parents=True, exist_ok=True)
wav_path = AUDIO / "sunset-funk-master.wav"
with wave.open(str(wav_path), "wb") as output:
    output.setnchannels(2)
    output.setsampwidth(2)
    output.setframerate(FS)
    output.writeframes(pcm.tobytes())

peak = float(np.max(np.abs(mix)))
rms = float(np.sqrt(np.mean(mix ** 2)))
seam = float(np.max(np.abs(mix[0] - mix[-1])))
step95 = float(np.percentile(np.abs(np.diff(mix, axis=0)), 95))
record = {
    "title": "Sunset Pedal",
    "date": "2026-12-09",
    "ai_tool": "Codex (OpenAI)",
    "underlying_model_version": None,
    "actual_method": "Original composition and code synthesis",
    "generation_note": "Written with Codex coding assistance; synthesised directly from mathematical oscillators, envelopes and generated noise in NumPy. No dedicated music-generation model or external recording was used.",
    "creative_brief": "An original, relaxed instrumental funk loop for a sunset beach cycling scene, with syncopated bass, tight drums, mild sixteenth-note swing, short electric-piano/clav chords and a sparse original lead.",
    "tempo_bpm": BPM,
    "meter": "4/4",
    "bars": BARS,
    "chord_sequence": "Dm9 x2 bars, G13 x2, Fmaj9 x2, A9sus4 x2; repeat with rhythmic variations",
    "instruments": ["additive plucked electric-bass synthesis", "synthesised kick/snare/clap/hi-hats", "FM electric piano", "muted additive clav", "soft synthesised lead"],
    "samples_or_recordings": "None; all sound generated by this source code",
    "vocals": False,
    "seed": SEED,
    "numpy_version": np.__version__,
    "python": platform.python_version(),
    "wav": {"file": wav_path.name, "sample_rate_hz": FS, "channels": 2,
            "sample_format": "PCM signed16", "frames": N, "duration_seconds": N / FS,
            "bytes": wav_path.stat().st_size,
            "sha256": hashlib.sha256(wav_path.read_bytes()).hexdigest()},
    "validation": {
        "finite_samples": bool(np.isfinite(mix).all()),
        "clipped_pcm_samples": int(np.count_nonzero(np.abs(pcm.astype(np.int32)) >= 32767)),
        "peak_linear": peak, "peak_dbfs": 20 * math.log10(peak),
        "rms_linear": rms, "rms_dbfs": 20 * math.log10(rms),
        "boundary_adjacent_sample_delta": seam,
        "normal_adjacent_sample_delta_p95": step95,
        "loop_note": "Note tails and room reflections are circularly mixed across the boundary; WAV is loop-ready. Browser/codec-specific gapless behaviour should be checked in the actual player.",
        "review_note": "Signal and structural checks performed; no claim of human auditory review."
    },
    "bus_rms": {name: float(np.sqrt(np.mean(bus ** 2))) for name, bus in buses.items()},
    "bass_note_events": events,
}

# Optional MP3 encoding; the WAV master is also produced without this package.
try:
    import imageio_ffmpeg
except ImportError:
    record["mp3"] = {"status": "pending encoding"}
else:
    mp3_path = ASSETS / "sunset-funk.mp3"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), '-y', '-hide_banner', '-loglevel', 'error',
               '-i', str(wav_path), '-codec:a', 'libmp3lame', '-b:a', '160k',
               '-write_xing', '1', '-metadata', 'title=Sunset Pedal',
               '-metadata', 'artist=Zixuan.Wang / Codex-assisted composition',
               '-metadata', 'comment=Original composition and mathematical sound synthesis; no recordings or samples.',
               str(mp3_path)]
    options = {"capture_output": True, "text": True, "check": True}
    if os.name == 'nt':
        options['creationflags'] = subprocess.CREATE_NO_WINDOW
    subprocess.run(command, **options)
    record["mp3"] = {"file": "site/assets/" + mp3_path.name, "bitrate_kbit_per_second": 160,
                     "bytes": mp3_path.stat().st_size,
                     "sha256": hashlib.sha256(mp3_path.read_bytes()).hexdigest()}
    decode_command = [imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'error',
                      '-i', str(mp3_path), '-f', 'f32le', '-acodec', 'pcm_f32le',
                      '-ar', str(FS), '-ac', '2', 'pipe:1']
    decode_options = {"capture_output": True, "check": True}
    if os.name == 'nt':
        decode_options['creationflags'] = subprocess.CREATE_NO_WINDOW
    decoded_raw = subprocess.run(decode_command, **decode_options).stdout
    decoded = np.frombuffer(decoded_raw, dtype='<f4').reshape(-1, 2)
    decoded_peak = float(np.max(np.abs(decoded)))
    decoded_rms = float(np.sqrt(np.mean(decoded.astype(np.float64) ** 2)))
    record["mp3"]["decoded_validation"] = {
        "sample_rate_hz": FS, "channels": 2, "frames": int(decoded.shape[0]),
        "duration_seconds": decoded.shape[0] / FS,
        "matches_wav_length": bool(decoded.shape[0] == N),
        "finite_samples": bool(np.isfinite(decoded).all()),
        "peak_linear": decoded_peak, "peak_dbfs": 20 * math.log10(decoded_peak),
        "rms_dbfs": 20 * math.log10(decoded_rms),
        "samples_at_or_above_full_scale": int(np.count_nonzero(np.abs(decoded) >= 1)),
        "boundary_adjacent_sample_delta": float(np.max(np.abs(decoded[0] - decoded[-1]))),
    }

(AUDIO / "composition.json").write_text(json.dumps(record, indent=2), encoding='utf-8')
print(json.dumps({key: record[key] for key in ('title', 'tempo_bpm', 'bars', 'wav', 'mp3', 'validation', 'bus_rms')}, indent=2))
