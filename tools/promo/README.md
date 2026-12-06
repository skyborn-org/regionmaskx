# regionmaskx Promo Film & Demo GIF Pipeline

Reproducible, zero-npm cinema pipeline generating `docs/assets/regionmaskx-promo.mp4` (`1920×1080`, 60 fps H.264 + AAC) and `docs/assets/regionmaskx-demo.gif` (`1280×720`, 20 fps direct 128-color palette) using headless Google Chrome CDP, Node.js `v26+`, Python 3 stdlib, and `ffmpeg`.

## Files

- `scene.html`: Deterministic `1920×1080` beat-locked Canvas2D motion-graphics engine (`128 BPM`, 12 bars = `22.50 s`, sub-frame motion blur, film grain, light/dark architectural plates, latitude scanline & analytical Sutherland–Hodgman clipping, HEALPix nested quadtree pruning, 40-core server benchmark bars, and loop bookends). Open directly in any browser for interactive scrubbing (`Space`, `←`/`→`, `[`/`]`, `?t=12.0`).
- `gen_audio.py`: Pure Python 3 stdlib `48 kHz` stereo 128 BPM soundtrack and transition chime generator locked to the exact visual beat grid.
- `render.mjs`: Headless Chrome CDP controller piping lossless PNG frames to `ffmpeg` (`--fps=60`, `--duration=22.5`, `--stills`, `--gif-only`, `--mp4-only`).

## Storyboard (128 BPM · 12 Bars = 22.50 s)

| Act | Time | Theme | Focus |
| :--- | :--- | :--- | :--- |
| 1. Identity | `0.00–5.625 s` | Obsidian | Crop-mark bookend, emerald/cyan scanline ignition, `regionmaskx` emblem & wordmark reveal (*Pure-Rust Drop-in Replacement for `regionmask` · Zero GDAL/GEOS · `< 3 MiB` Wheel · 16 Offline Datasets (`RMXR` v2 `< 0.4 ms`)*) |
| 2. Spatial Engine | `5.625–11.25 s` | Obsidian → Bone Paper | Animated latitude scanline sweep across continents/country polygons + analytical Sutherland–Hodgman cell-polygon fractional clipping (`245× faster · 23× less RAM`) + native HEALPix nested quadtree pruning (`12.58M cells in 507 ms · 0 lon/lat alloc`) |
| 3. Server Benchmarks | `11.25–17.8125 s` | Bone Paper → Obsidian | 40-core Linux server bar comparisons: CESM2LE AR6 mean **2,070×** (`22.9s → 11.1ms`, `17.2 GiB → 630 MiB`), `regional_std` **1,990×**, `regional_quantile` **269×**, MODIS strided **163×**, `0.1°` `countries_50` **56×** + kinetic `2,070×` climax |
| 4. Migration & CTA | `17.8125–22.50 s` | Obsidian | One-line migration (`import regionmaskx as rmx`), `$ pip install regionmaskx`, `regionmaskx.readthedocs.io`, `github.com/skyborn-org/regionmaskx`, and seamless Frame 0 loop return |

## Reproduce (RAM Disk / Temp Dir)

```sh
export PYTHONDONTWRITEBYTECODE=1
export RMX_PROMO_TMP="${TMPDIR:-/tmp}/rmx_promo_tmp"

python3 -B tools/promo/gen_audio.py --out "$RMX_PROMO_TMP/bgm.wav"
node tools/promo/render.mjs --fps=60 --duration=22.5 --stills
node tools/promo/render.mjs --fps=60 --duration=22.5
rm -rf "$RMX_PROMO_TMP"
```
