# regionmaskx Promo Film & Demo GIF Pipeline (Style C · Isometric Exploded Layers)

Reproducible, zero-npm cinema pipeline generating `docs/assets/regionmaskx-promo.mp4` (`1920×1080`, 60 fps H.264 + AAC) and `docs/assets/regionmaskx-demo.gif` (`1280×720`, 20 fps 128-color palette) using headless Google Chrome CDP, Node.js, Python 3 stdlib (+ `pyshp`/`shapely` for offline Natural Earth export), and `ffmpeg`.

## Files

- `export_world_geom.py`: Exports simplified real Natural Earth 1:110m coastlines (`ne_110m_land.shp`) and dissolved macro-region polygons (`ne_110m_admin_0_countries.shp`) into `world_geom.js`.
- `world_geom.js`: Auto-generated Natural Earth coastline, country border, and macro-region geometry loaded by `scene.html`.
- `scene.html`: Deterministic `1920×1080` bright architectural gallery Canvas2D engine (`#F7F6F2` warm porcelain, `#036BA0` cobalt / `#F4A82C` amber-gold / `#DC5D18` copper aligned with `docs/assets/regionmaskx-logo.svg`, zero teal/green; `128 BPM`, 12 bars = `22.50 s`, sub-frame motion blur, and seamless loop bookends). Open directly in any browser for interactive scrubbing (`Space`, `←`/`→`, `[`/`]`, `?t=7.9`).
- `gen_audio.py`: Pure Python 3 stdlib `48 kHz` stereo 128 BPM bright scientific-editorial marimba & plucked-synth soundtrack generator locked to the 4-act storyboard.
- `render.mjs`: Headless Chrome CDP controller piping lossless PNG frames to `ffmpeg` (`--fps=60`, `--duration=22.5`, `--stills`, `--gif-only`, `--mp4-only`).

## Storyboard (128 BPM · 12 Bars = 22.50 s)

| Act | Time | Focus |
| :--- | :--- | :--- |
| 1. Gallery Opener | `0.00–4.50 s` | Centered fixed Logo 2 + `regionmaskx` wordmark + spec pills (*Pure-Rust Spatial Masking & Fused Zonal Stats · Zero GDAL/GEOS*), gliding smoothly into the compact 4-layer isometric stack |
| 2. Isometric Exploded Layers | `4.50–11.50 s` | 4-layer architectural explosion: **L1** Natural Earth coastlines & vector regions (`16 offline RMXR v2 packs · < 0.6 ms`); **L2** Morphing mesh (`Regular Lat–Lon` → `Curvilinear Tripolar`); **L3** Parallel Rust `8×8` tile sweep & `mask_3D_frac` weights with vertical alignment rays; **L4** Transparent **Nested HEALPix Quadtree** wireframe (`12.58M cells · 0 lon/lat alloc`) + top-right `ReductionPlan` live stats sparkline |
| 3. Fusion & Benchmarks | `11.50–17.50 s` | Layers compress into one unified fused plate (*"One Fused Pass · Zero 3D Intermediate Allocation"*), followed by multi-core Linux editorial benchmark cards (`2,070×` Ensemble AR6 mean, `27.2× less RAM`, `245×` `mask_3D_frac`, `507 ms` HEALPix) |
| 4. Migration & Loop Return | `17.50–22.50 s` | One-line drop-in migration (`import regionmaskx as regionmask`), `pip install regionmaskx`, docs/repo links, and seamless return to Frame 0 |

## Reproduce

```sh
export PYTHONDONTWRITEBYTECODE=1
export RMX_PROMO_TMP="${TMPDIR:-/tmp}/rmx_promo_v2"

python3 -B tools/promo/export_world_geom.py
python3 -B tools/promo/gen_audio.py --out "$RMX_PROMO_TMP/bgm.wav"
node tools/promo/render.mjs --fps=60 --duration=22.5 --stills
node tools/promo/render.mjs --fps=60 --duration=22.5
rm -rf "$RMX_PROMO_TMP"
```
