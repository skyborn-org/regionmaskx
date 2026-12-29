#!/usr/bin/env python3
"""Pure Python stdlib 128 BPM bright scientific-editorial soundtrack generator.

Warm marimba, plucked-synth arpeggios, soft electric-piano pads, and crisp
tactile percussion locked to the 4-act Style C isometric storyboard:
- BPM = 128.0, BEAT = 0.46875 s, BAR = 1.875 s, DURATION = 22.50 s (12 bars).
- Act 1 (0.0-4.5s): Bright gallery opener
- Act 2 (4.5-11.5s): Hero isometric 4-layer explosion & 8x8 tile sweeps
- Act 3 (11.5-17.5s): Fused plate compression & 2,070x benchmark cards
- Act 4 (17.5-22.5s): One-line migration & seamless loop settle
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


def _add_marimba(
    left: array, right: array, t0: float, freq: float, pan: float = 0.5, gain: float = 0.22
) -> None:
    """Warm resonant marimba / wooden bar tone with fast mallet transient."""
    s0 = int(t0 * SAMPLE_RATE)
    dur_s = 0.52
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        attack = 1.0 - math.exp(-dt * 950.0)
        body = (
            math.sin(2.0 * math.pi * freq * dt) * math.exp(-dt * 7.2) * 0.72
            + math.sin(2.0 * math.pi * (freq * 4.0) * dt) * math.exp(-dt * 28.0) * 0.22
            + math.sin(2.0 * math.pi * (freq * 2.0) * dt) * math.exp(-dt * 14.0) * 0.14
        )
        sig = body * attack * gain
        left[i] += sig * (1.0 - pan) * 1.28
        right[i] += sig * pan * 1.28


def _add_pluck_synth(
    left: array, right: array, t0: float, freq: float, pan: float = 0.5, gain: float = 0.14
) -> None:
    """Crisp bright editorial plucked synth (glassy fifths + soft decay)."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + 0.36) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        attack = 1.0 - math.exp(-dt * 650.0)
        env = attack * math.exp(-dt * 11.5)
        sig = (
            (
                math.sin(2.0 * math.pi * freq * dt) * 0.65
                + math.sin(2.0 * math.pi * (freq * 2.0) * dt) * 0.24
                + math.sin(2.0 * math.pi * (freq * 3.0) * dt) * 0.08
            )
            * env
            * gain
        )
        left[i] += sig * (1.0 - pan) * 1.25
        right[i] += sig * pan * 1.25


def _add_warm_pad(
    left: array,
    right: array,
    t0: float,
    dur_s: float,
    freqs: tuple[float, ...],
    gain: float = 0.12,
) -> None:
    """Warm electric-piano / architectural harmonic bed."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    attack = min(0.32, dur_s * 0.22)
    release = min(0.50, dur_s * 0.30)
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
            det = 1.0 + (idx - 1.5) * 0.0014
            s_l = math.sin(2.0 * math.pi * f * det * dt)
            s_r = math.sin(2.0 * math.pi * f * (2.0 - det) * dt)
            # Gentle Rhodes bell harmonic at onset
            bell = 0.12 * math.exp(-dt * 3.5) * math.sin(2.0 * math.pi * (f * 2.0) * dt)
            val_l += s_l + bell
            val_r += s_r + bell
        n_inv = gain / len(freqs)
        left[i] += val_l * env * n_inv
        right[i] += val_r * env * n_inv


def _add_warm_bass(
    left: array, right: array, t0: float, freq: float, dur_s: float, gain: float = 0.20
) -> None:
    """Round upright/warm-synth bass note (clean fundamental + soft 2nd harmonic)."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + dur_s) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        rem = (s1 - i) / SAMPLE_RATE
        env = (1.0 - math.exp(-dt * 180.0)) * math.exp(-dt / max(0.08, dur_s * 0.72))
        if rem < 0.015:
            env *= max(0.0, rem / 0.015)
        sig = (
            (
                math.sin(2.0 * math.pi * freq * dt) * 0.78
                + math.sin(2.0 * math.pi * (freq * 2.0) * dt) * math.exp(-dt * 7.0) * 0.22
            )
            * env
            * gain
        )
        left[i] += sig
        right[i] += sig


def _add_soft_pulse_kick(left: array, right: array, t0: float, gain: float = 0.42) -> None:
    """Tactile, tight editorial pulse kick (never harsh)."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + int(0.18 * SAMPLE_RATE))
    phase = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        freq = 54.0 + 78.0 * math.exp(-dt * 38.0)
        phase += 2.0 * math.pi * freq / SAMPLE_RATE
        env = math.exp(-dt * 14.0) * (1.0 - math.exp(-dt * 700.0))
        sig = math.sin(phase) * env * gain
        left[i] += sig
        right[i] += sig


def _add_woodblock_tick(
    left: array, right: array, t0: float, freq: float = 1180.0, pan: float = 0.5, gain: float = 0.09
) -> None:
    """Crisp precision woodblock / tick accent."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + int(0.055 * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        env = (1.0 - math.exp(-dt * 1800.0)) * math.exp(-dt * 68.0)
        sig = (
            (math.sin(2.0 * math.pi * freq * dt) * 0.72 + math.sin(2.0 * math.pi * (freq * 1.48) * dt) * 0.28)
            * env
            * gain
        )
        left[i] += sig * (1.0 - pan) * 1.2
        right[i] += sig * pan * 1.2


def _add_shaker(left: array, right: array, rng: random.Random, t0: float, accent: float = 1.0) -> None:
    """Light, airy brushed shaker."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, s0 + int(0.048 * SAMPLE_RATE))
    prev = 0.0
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        n = rng.uniform(-1.0, 1.0)
        hp = n - 0.88 * prev
        prev = n
        env = math.exp(-dt * 85.0) * (1.0 - math.exp(-dt * 1500.0))
        sig = hp * env * 0.055 * accent
        pan = 0.62 if (s0 & 1) else 0.38
        left[i] += sig * (1.0 - pan) * 1.2
        right[i] += sig * pan * 1.2


def _add_editorial_chime(left: array, right: array, t0: float, freq: float, gain: float = 0.16) -> None:
    """Clear glass-marimba harmonic transition chime."""
    s0 = int(t0 * SAMPLE_RATE)
    s1 = min(NUM_SAMPLES, int((t0 + 0.95) * SAMPLE_RATE))
    for i in range(max(0, s0), s1):
        dt = (i - s0) / SAMPLE_RATE
        env = (1.0 - math.exp(-dt * 850.0)) * math.exp(-dt * 4.5)
        sig = (
            (
                math.sin(2.0 * math.pi * freq * dt) * 0.68
                + math.sin(2.0 * math.pi * (freq * 2.0) * dt) * 0.24
                + math.sin(2.0 * math.pi * (freq * 3.0) * dt) * 0.08
            )
            * env
            * gain
        )
        left[i] += sig * 0.94
        right[i] += sig * 1.06


def render_soundtrack(out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    left = array("f", [0.0]) * NUM_SAMPLES
    right = array("f", [0.0]) * NUM_SAMPLES
    rng = random.Random(20261206)

    # Uplifting D Major / Lydian progression:
    # Dmaj9 -> Gmaj7 -> Bm7 -> A6sus4 -> Gmaj9 -> A6 -> Dmaj9 -> Gmaj9 -> A -> Dmaj9
    # Roots (Hz) per bar (12 bars total):
    bar_roots = [
        73.42,  # Bar 0: D2  (Act 1 Gallery Opener)
        73.42,  # Bar 1: D2  (Act 1 Stack Hint)
        98.00,  # Bar 2: G2  (Transition into Act 2 Explosion at 4.50s)
        98.00,  # Bar 3: G2  (Act 2 Curvilinear Tripolar morph)
        123.47,  # Bar 4: B2  (Act 2 HEALPix + 8x8 tile sweep)
        110.00,  # Bar 5: A2  (Act 2 ReductionPlan streaming)
        98.00,  # Bar 6: G2  (Act 3 Fused plate compression at 11.50s)
        110.00,  # Bar 7: A2  (Act 3 Benchmark bars)
        146.83,  # Bar 8: D3  (Act 3 2,070x & 27.2x climax)
        98.00,  # Bar 9: G2  (Act 4 Migration card at 17.50s)
        110.00,  # Bar 10: A2 (Act 4 CTA cards)
        73.42,  # Bar 11: D2 (Act 4 Seamless loop bookend settle)
    ]

    chords = {
        0: (293.66, 369.99, 440.00, 554.37),  # Dmaj7/9
        2: (246.94, 293.66, 369.99, 493.88),  # Gmaj7
        4: (246.94, 329.63, 369.99, 440.00),  # Bm7/11
        5: (220.00, 329.63, 369.99, 493.88),  # A6sus2
        6: (246.94, 293.66, 369.99, 440.00),  # Gmaj9
        7: (220.00, 277.18, 329.63, 440.00),  # A major
        8: (293.66, 369.99, 440.00, 587.33),  # D major bright lift
        9: (246.94, 293.66, 369.99, 493.88),  # Gmaj7
        10: (220.00, 277.18, 329.63, 493.88),  # A9sus4
        11: (293.66, 369.99, 440.00, 554.37),  # Dmaj7/9 loop resolution
    }

    for bar_idx, freqs in chords.items():
        dur = 2.0 * BAR if bar_idx in (0, 2) else BAR
        gain = 0.11 if bar_idx < 6 else (0.14 if bar_idx in (8, 9) else 0.11)
        _add_warm_pad(left, right, bar_idx * BAR, dur, freqs, gain=gain)

    # D Major pentatonic / Lydian marimba & pluck patterns
    marimba_notes = [587.33, 659.25, 739.99, 880.00, 987.77, 1174.66]  # D5, E5, F#5, A5, B5, D6
    arp_pattern = [0, 2, 3, 5, 4, 3, 2, 1]

    for beat_idx in range(48):
        bar = beat_idx // 4
        b_in_bar = beat_idx % 4
        t = beat_idx * BEAT

        # Soft editorial pulse kick (Acts 1b-3 and early Act 4, eases off at loop boundary)
        if 2 <= beat_idx <= 43:
            if b_in_bar in (0, 2) or (bar >= 3 and b_in_bar in (1, 3) and beat_idx not in (31,)):
                k_gain = 0.44 if bar in (6, 7, 8) else 0.34
                _add_soft_pulse_kick(left, right, t, gain=k_gain)

        # Tactile woodblock & light shaker groove
        if 2 <= beat_idx <= 45:
            for sub in range(4):
                st = t + sub * (BEAT * 0.25)
                if sub in (0, 2):
                    _add_shaker(left, right, rng, st, accent=0.9 if sub == 0 else 0.55)
                elif bar >= 3 and sub == 3:
                    _add_shaker(left, right, rng, st, accent=0.35)

                # Precision woodblock tick on offbeats during Act 2 & Act 3
                if 2 <= bar <= 9 and sub == 2 and (b_in_bar in (1, 3)):
                    _add_woodblock_tick(
                        left,
                        right,
                        st,
                        freq=1240.0 if b_in_bar == 1 else 1480.0,
                        pan=0.65 if b_in_bar == 1 else 0.35,
                        gain=0.07,
                    )

                # Marimba melodic ostinato (eighth-note subdivisions)
                if sub in (0, 2) and beat_idx <= 45:
                    step = (beat_idx * 2 + (sub // 2)) % len(arp_pattern)
                    note_idx = arp_pattern[step]
                    freq = marimba_notes[note_idx]
                    pan = 0.5 + 0.24 * math.sin(beat_idx * 0.7 + sub)
                    m_gain = 0.16 if bar < 3 else (0.19 if bar < 9 else 0.15)
                    _add_marimba(left, right, st, freq, pan=pan, gain=m_gain)

                # Bright plucked synth sparkle during Act 2 explosion and Act 3 benchmarks
                if 3 <= bar <= 9 and sub in (1, 3) and (beat_idx % 2 == 0 or bar in (4, 5, 8)):
                    p_freq = marimba_notes[(step + 2) % len(marimba_notes)]
                    _add_pluck_synth(left, right, st, p_freq, pan=0.5 - 0.26 * math.sin(beat_idx), gain=0.095)

        # Warm upright bass on strong rhythmic divisions
        root = bar_roots[bar]
        if 1 <= bar <= 10 and beat_idx <= 43:
            _add_warm_bass(left, right, t, root, BEAT * 0.85, gain=0.21 if bar >= 3 else 0.16)
            if bar >= 3 and b_in_bar in (1, 3):
                _add_warm_bass(left, right, t + BEAT * 0.5, root * 1.5, BEAT * 0.42, gain=0.14)

    # Exact act-boundary chimes aligned to the 4-act visual transitions
    _add_editorial_chime(left, right, 0.00, 1174.66, gain=0.14)  # Act 1 Gallery opener (D6)
    _add_editorial_chime(left, right, 4.50, 987.77, gain=0.18)  # Act 2 Hero 4-layer explosion (B5)
    _add_editorial_chime(left, right, 6.80, 1174.66, gain=0.15)  # Act 2 Curvilinear Tripolar morph (D6)
    _add_editorial_chime(left, right, 9.00, 1318.51, gain=0.16)  # Act 2 HEALPix + 8x8 tile sweep (E6)
    _add_editorial_chime(left, right, 11.50, 1479.98, gain=0.20)  # Act 3 Fused plate compression (F#6)
    _add_editorial_chime(left, right, 14.06, 1760.00, gain=0.18)  # Act 3 2,070x benchmark highlight (A6)
    _add_editorial_chime(left, right, 17.50, 1174.66, gain=0.17)  # Act 4 One-line migration card (D6)
    _add_editorial_chime(left, right, 20.625, 880.00, gain=0.15)  # Act 4 Seamless loop bookend (A5)

    # Loop-clean fade-in (20 ms) and fade-out (120 ms), normalized cleanly to -1.0 dBTP
    fade_in = int(0.020 * SAMPLE_RATE)
    fade_out = int(0.120 * SAMPLE_RATE)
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
        left[i] = math.tanh(left[i] * 0.88)
        right[i] = math.tanh(right[i] * 0.88)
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
        description="Generate bright 128 BPM soundtrack WAV for regionmaskx Style C promo film."
    )
    parser.add_argument("--out", required=True, help="Output WAV path")
    args = parser.parse_args()
    out_path = Path(args.out)
    render_soundtrack(out_path)
    print(f"Generated soundtrack: {out_path} ({DURATION:.2f}s @ {SAMPLE_RATE} Hz stereo)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
