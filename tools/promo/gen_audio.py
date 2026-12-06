#!/usr/bin/env python3
"""Pure Python stdlib 128 BPM procedural soundtrack generator for regionmaskx promo film.

Locked identically to the 12-bar / 22.50s beat grid in `tools/promo/scene.html`:
- BPM = 128.0, BEAT = 0.46875s, BAR = 1.875s, DURATION = 22.50s (48 beats).
- Normalized cleanly to -1.0 dBTP peak without clipping.
"""

from __future__ import annotations

import argparse
from array import array
import math
from pathlib import Path
import random
import struct
import sys
import wave

sys.dont_write_bytecode = True

SAMPLE_RATE = 48_000
BPM = 128.0
BEAT = 60.0 / BPM  # 0.46875 s
BAR = 4.0 * BEAT  # 1.875 s
DURATION = 12.0 * BAR  # 22.50 s
NUM_SAMPLES = int(round(DURATION * SAMPLE_RATE))


def _clamp16(x: float) -> int:
    if x >= 1.0:
        return 32767
    if x <= -1.0:
        return -32768
    return int(round(x * 32767.0))


def _add_kick(left: array, right: array, t0: float, gain: float = 0.68) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    dur = int(0.30 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + dur)
    phase = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        freq = 44.0 + 114.0 * math.exp(-dt * 42.0)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        env = math.exp(-dt * 9.8) * (1.0 - math.exp(-dt * 650.0))
        click = math.exp(-dt * 185.0) * 0.26
        sig = math.tanh((math.sin(phase) * 1.32 + click) * env) * gain
        left[i] += sig
        right[i] += sig


def _add_snare(left: array, right: array, rng: random.Random, t0: float, gain: float = 0.34) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    dur = int(0.21 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + dur)
    lp = 0.0
    hp_prev = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        n = rng.uniform(-1.0, 1.0)
        lp += 0.32 * (n - lp)
        hp = n - lp * 0.55
        hp_diff = hp - 0.85 * hp_prev
        hp_prev = hp
        noise_env = math.exp(-dt * 24.0)
        body_env = math.exp(-dt * 34.0)
        body = math.sin(2.0 * math.pi * (198.0 - 52.0 * dt) * dt) * body_env * 0.52
        sig = (hp_diff * noise_env * 0.72 + body) * gain
        left[i] += sig * 0.96
        right[i] += sig * 1.04


def _add_hat(left: array, right: array, rng: random.Random, t0: float, accent: float = 1.0) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    dur = int(0.062 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + dur)
    prev = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        n = rng.uniform(-1.0, 1.0)
        hp = n - 0.92 * prev
        prev = n
        ring = math.sin(2.0 * math.pi * 6540.0 * dt) * 0.17 + math.sin(2.0 * math.pi * 9480.0 * dt) * 0.13
        env = math.exp(-dt * 74.0) * (1.0 - math.exp(-dt * 2400.0))
        sig = (hp * 0.52 + ring) * env * 0.13 * accent
        pan = 0.06 if (s0 & 1) else -0.06
        left[i] += sig * (1.0 - pan)
        right[i] += sig * (1.0 + pan)


def _add_bass_note(
    left: array,
    right: array,
    t0: float,
    freq: float,
    dur_s: float,
    cutoff: float,
    gain: float = 0.23,
) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    phase1 = 0.0
    phase2 = 0.14
    lp = 0.0
    alpha = min(0.95, 2.0 * math.pi * cutoff / SAMPLE_RATE)
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        phase1 = (phase1 + freq / SAMPLE_RATE) % 1.0
        phase2 = (phase2 + (freq * 1.003) / SAMPLE_RATE) % 1.0
        saw = (2.0 * phase1 - 1.0) * 0.54 + (2.0 * phase2 - 1.0) * 0.46
        sub = math.sin(2.0 * math.pi * phase1) * 0.78
        lp += alpha * (saw - lp)
        env = (1.0 - math.exp(-dt * 320.0)) * math.exp(-dt / max(0.04, dur_s * 0.65))
        rem = t0 + dur_s - (i / SAMPLE_RATE)
        if rem < 0.012:
            env *= max(0.0, rem / 0.012)
        left[i] += (lp * 0.64 + sub * 0.56) * env * gain
        right[i] += (lp * 0.67 + sub * 0.53) * env * gain


def _add_pad_chord(
    left: array,
    right: array,
    t0: float,
    dur_s: float,
    freqs: tuple[float, ...],
    gain: float = 0.11,
) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    attack = min(0.28, dur_s * 0.25)
    release = min(0.45, dur_s * 0.35)
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        rem = (s1 - i) / SAMPLE_RATE
        env = 1.0
        if dt < attack:
            env *= dt / attack
        if rem < release:
            env *= rem / release
        val_l = 0.0
        val_r = 0.0
        for idx, f in enumerate(freqs):
            det = 1.0 + (idx - 1.5) * 0.0019
            s_l = math.sin(2.0 * math.pi * f * det * dt)
            s_r = math.sin(2.0 * math.pi * f * (2.0 - det) * dt)
            over = 0.16 * math.sin(2.0 * math.pi * (f * 2.0) * dt)
            val_l += s_l + over
            val_r += s_r + over
        n_inv = gain / len(freqs)
        left[i] += val_l * env * n_inv
        right[i] += val_r * env * n_inv


def _add_arp_pluck(left: array, right: array, t0: float, freq: float, pan: float, gain: float = 0.09) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + 0.28) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        env = (1.0 - math.exp(-dt * 420.0)) * math.exp(-dt * 15.0)
        sig = (
            (math.sin(2.0 * math.pi * freq * dt) * 0.72 + math.sin(2.0 * math.pi * freq * 2.0 * dt) * 0.22)
            * env
            * gain
        )
        left[i] += sig * (1.0 - pan) * 1.25
        right[i] += sig * pan * 1.25


def _add_chime(left: array, right: array, t0: float, freq: float, gain: float = 0.23) -> None:
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + 1.05) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        env = (1.0 - math.exp(-dt * 900.0)) * math.exp(-dt * 4.2)
        sig = (
            (
                math.sin(2.0 * math.pi * freq * dt) * 0.65
                + math.sin(2.0 * math.pi * freq * 2.0 * dt) * 0.25
                + math.sin(2.0 * math.pi * freq * 3.01 * dt) * 0.10
            )
            * env
            * gain
        )
        left[i] += sig * 0.94
        right[i] += sig * 1.06


def _add_riser(
    left: array,
    right: array,
    rng: random.Random,
    t_end: float,
    dur_s: float = 0.70,
    gain: float = 0.18,
) -> None:
    t0 = max(0.0, t_end - dur_s)
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int(t_end * SAMPLE_RATE))
    lp = 0.0
    total = max(1, s1 - s0)
    for i in range(s0, s1):
        u = (i - s0) / total
        alpha = 0.02 + 0.55 * (u * u)
        n = rng.uniform(-1.0, 1.0)
        lp += alpha * (n - lp)
        env = (u * u * u) * gain
        if i > s1 - 240:
            env *= (s1 - i) / 240.0
        left[i] += lp * env
        right[i] += lp * env


def render_soundtrack(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left = array("f", [0.0]) * NUM_SAMPLES
    right = array("f", [0.0]) * NUM_SAMPLES
    rng = random.Random(20261206)

    # 12-bar progression in E minor (Em9 -> Cmaj7 -> D6 -> Bm7 -> Em9 -> Cmaj7 -> D -> Em9)
    bar_roots = [
        82.41,  # Bar 0 (E2) intro scanline ignition
        82.41,  # Bar 1 (E2) REGIONMASKX drop
        65.41,  # Bar 2 (C2) identity specs
        73.42,  # Bar 3 (D2) Act 2 scanline & Sutherland-Hodgman
        82.41,  # Bar 4 (E2) fractional clip & HEALPix quadtree
        61.74,  # Bar 5 (B1) 12.58M cells in 507 ms
        65.41,  # Bar 6 (C2) Act 3 40-core server benchmarks
        73.42,  # Bar 7 (D2) bar comparisons
        82.41,  # Bar 8 (E2) 2,070x climax impact
        98.00,  # Bar 9 (G2) climax slabs -> Act 4 transition
        65.41,  # Bar 10 (C2) One-line migration & CTA
        82.41,  # Bar 11 (E2) bookend settle
    ]
    chords = {
        0: (164.81, 246.94, 293.66, 369.99),  # Em9
        2: (130.81, 196.00, 246.94, 329.63),  # Cmaj7
        3: (146.83, 220.00, 246.94, 369.99),  # D6
        4: (164.81, 246.94, 329.63, 392.00),  # Em7
        5: (123.47, 185.00, 220.00, 293.66),  # Bm7
        6: (130.81, 196.00, 246.94, 329.63),  # Cmaj7
        7: (146.83, 220.00, 293.66, 369.99),  # Dmaj7
        8: (164.81, 246.94, 329.63, 493.88),  # E power climax
        10: (130.81, 196.00, 246.94, 329.63),  # Cmaj7
        11: (164.81, 246.94, 293.66, 369.99),  # Em9 resolution
    }

    for bar_idx, freqs in chords.items():
        dur = 2.0 * BAR if bar_idx in (0, 8) else BAR
        _add_pad_chord(left, right, bar_idx * BAR, dur, freqs, gain=0.11 if bar_idx < 8 else 0.13)

    # Kicks, snares, hats, bassline, and arpeggiator synced strictly to 48 beats
    arp_scale = (329.63, 392.00, 493.88, 587.33, 659.25)
    for beat_idx in range(48):
        bar = beat_idx // 4
        b_in_bar = beat_idx % 4
        t = beat_idx * BEAT

        if bar == 0:
            if beat_idx in (0, 2):
                _add_kick(left, right, t, gain=0.50)
        elif beat_idx not in (31, 46, 47):
            _add_kick(left, right, t, gain=0.74 if bar >= 8 else 0.66)

        if bar >= 1 and b_in_bar in (1, 3) and beat_idx < 45:
            _add_snare(left, right, rng, t, gain=0.36 if bar >= 8 else 0.30)

        if 1 <= bar <= 10:
            for sub in range(4):
                st = t + sub * (BEAT * 0.25)
                acc = 1.0 if sub == 2 else (0.65 if sub == 0 else 0.35)
                if bar >= 3 or sub in (0, 2):
                    _add_hat(left, right, rng, st, accent=acc)
                if bar in (3, 4, 5, 9, 10) and sub in (0, 2):
                    arp_f = arp_scale[(beat_idx * 2 + sub) % len(arp_scale)]
                    pan = 0.5 + 0.28 * math.sin(beat_idx * 0.8 + sub)
                    _add_arp_pluck(left, right, st, arp_f, pan, gain=0.075)

        root = bar_roots[bar]
        cutoff = 430.0 + 90.0 * bar if bar < 10 else 620.0
        if bar >= 1 and beat_idx not in (46, 47):
            for half in range(2):
                bt = t + half * (BEAT * 0.5)
                note_f = root if half == 0 else (root * 2.0 if (beat_idx % 2 == 1) else root * 1.5)
                _add_bass_note(
                    left, right, bt, note_f, BEAT * 0.44, cutoff=cutoff, gain=0.22 if bar >= 3 else 0.16
                )

    # Beat-locked transitions
    _add_chime(left, right, 0.0, 659.25, gain=0.21)  # Ignition E5
    _add_chime(left, right, 1.0 * BAR, 987.77, gain=0.25)  # REGIONMASKX drop B5
    _add_riser(left, right, rng, 3.0 * BAR, dur_s=0.68)  # Into Act 2 Spatial Engine
    _add_chime(left, right, 3.0 * BAR, 783.99, gain=0.22)  # Act 2 scanline chime
    _add_chime(left, right, 4.5 * BAR, 880.00, gain=0.20)  # HEALPix quadtree shift
    _add_riser(left, right, rng, 6.0 * BAR, dur_s=0.70)  # Into Act 3 Benchmarks
    _add_chime(left, right, 6.0 * BAR, 783.99, gain=0.22)  # Benchmark start
    _add_riser(left, right, rng, 8.0 * BAR, dur_s=0.72)  # Into 2,070x Climax
    _add_chime(left, right, 8.0 * BAR, 1318.51, gain=0.27)  # 2,070x climax E6
    _add_chime(left, right, 9.5 * BAR, 987.77, gain=0.23)  # Act 4 Migration & CTA
    _add_chime(left, right, 11.0 * BAR, 659.25, gain=0.22)  # Bookend settle E5

    # Loop-clean fade-in (15 ms) and fade-out (90 ms), plus -1.0 dBTP mastering ceiling
    fade_in = int(0.015 * SAMPLE_RATE)
    fade_out = int(0.090 * SAMPLE_RATE)
    peak = 1e-9
    for i in range(NUM_SAMPLES):
        if i < fade_in:
            g = i / fade_in
            left[i] *= g
            right[i] *= g
        elif i >= NUM_SAMPLES - fade_out:
            g = (NUM_SAMPLES - 1 - i) / fade_out
            left[i] *= g
            right[i] *= g
        left[i] = math.tanh(left[i] * 0.92)
        right[i] = math.tanh(right[i] * 0.92)
        peak = max(peak, abs(left[i]), abs(right[i]))

    norm = 0.89 / peak
    pcm = bytearray(NUM_SAMPLES * 4)
    for i in range(NUM_SAMPLES):
        struct.pack_into("<hh", pcm, i * 4, _clamp16(left[i] * norm), _clamp16(right[i] * norm))

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 128 BPM soundtrack WAV for regionmaskx promo film."
    )
    parser.add_argument("--out", required=True, help="Output WAV path")
    args = parser.parse_args()
    out_path = Path(args.out)
    render_soundtrack(out_path)
    print(f"Generated soundtrack: {out_path} ({DURATION:.2f}s @ {SAMPLE_RATE} Hz stereo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
