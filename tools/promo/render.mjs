#!/usr/bin/env node
// Pure Node.js deterministic promo renderer (zero npm/Playwright).
// Drives headless Google Chrome via CDP WebSocket -> pipes PNG frames to ffmpeg.

import { spawn } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const ROOT = path.resolve(import.meta.dirname, '..', '..');
const SCENE_URL = `${pathToFileURL(path.join(ROOT, 'tools', 'promo', 'scene.html')).href}?render=1`;
const CHROME_BIN = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const FFMPEG_BIN = '/opt/homebrew/bin/ffmpeg';

function resolveScratchBase() {
  if (process.env.RMX_PROMO_TMP) return process.env.RMX_PROMO_TMP;
  return path.join(os.tmpdir(), 'rmx_promo_tmp');
}

const SCRATCH_BASE = resolveScratchBase();
const PROFILE_DIR = path.join(SCRATCH_BASE, 'chrome-profile');
const CACHE_DIR = path.join(PROFILE_DIR, 'cache');
const STILLS_DIR = path.join(SCRATCH_BASE, 'stills');
const DEFAULT_WAV = path.join(SCRATCH_BASE, 'bgm.wav');

const OUT_MP4 = path.join(ROOT, 'docs', 'assets', 'regionmaskx-promo.mp4');
const OUT_GIF = path.join(ROOT, 'docs', 'assets', 'regionmaskx-demo.gif');
const OUT_POSTER = path.join(ROOT, 'docs', 'assets', 'regionmaskx-promo-poster.jpg');
const POSTER_SEC = getNumArg('--poster-sec=', 9.6);

const args = process.argv.slice(2);
function getNumArg(prefix, fallback) {
  const hit = args.find((a) => a.startsWith(prefix));
  if (!hit) return fallback;
  const val = Number(hit.slice(prefix.length));
  return Number.isFinite(val) && val > 0 ? val : fallback;
}

const FPS = getNumArg('--fps=', 60);
const DURATION_SEC = getNumArg('--duration=', 22.5);
const TOTAL_FRAMES = Math.round(FPS * DURATION_SEC); // 1350 frames @ 60 fps

const GIF_WIDTH = getNumArg('--gif-width=', 1280);
const GIF_HEIGHT = Math.round((GIF_WIDTH * 9) / 16);
const GIF_FPS = getNumArg('--gif-fps=', 20);
const GIF_FRAMES = getNumArg('--gif-frames=', 280); // 14.0s showcase sweep across all 4 acts

const STILLS_ONLY = args.includes('--stills');
const GIF_ONLY = args.includes('--gif-only');
const MP4_ONLY = args.includes('--mp4-only');
const POSTER_ONLY = args.includes('--poster');

function ensureDirs() {
  for (const dir of [PROFILE_DIR, CACHE_DIR, STILLS_DIR, path.join(SCRATCH_BASE, 'tmp'), path.dirname(OUT_MP4)]) {
    fs.mkdirSync(dir, { recursive: true });
  }
}

async function launchChrome() {
  const proc = spawn(
    CHROME_BIN,
    [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--disable-dev-shm-usage',
      '--hide-scrollbars',
      '--window-size=1920,1080',
      '--remote-debugging-port=0',
      `--user-data-dir=${PROFILE_DIR}`,
      `--disk-cache-dir=${CACHE_DIR}`,
      'about:blank',
    ],
    {
      env: { ...process.env, TMPDIR: path.join(SCRATCH_BASE, 'tmp') },
      stdio: ['ignore', 'ignore', 'pipe'],
    }
  );

  const wsBrowserUrl = await new Promise((resolve, reject) => {
    let buf = '';
    const timer = setTimeout(() => reject(new Error('Chrome DevTools startup timeout')), 15000);
    proc.stderr.on('data', (chunk) => {
      buf += chunk.toString('utf8');
      const m = buf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolve(m[1]);
      }
    });
    proc.once('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Chrome exited early with code ${code}: ${buf}`));
    });
  });

  const baseHttp = wsBrowserUrl.replace(/^ws:/, 'http:').replace(/\/devtools\/browser\/.*$/, '');
  const targets = await (await fetch(`${baseHttp}/json/list`)).json();
  let pageTarget = targets.find((t) => t.type === 'page');
  if (!pageTarget) {
    pageTarget = await (await fetch(`${baseHttp}/json/new?about:blank`, { method: 'PUT' })).json();
  }
  return { proc, wsUrl: pageTarget.webSocketDebuggerUrl };
}

class CdpClient {
  constructor(wsUrl) {
    this.ws = new WebSocket(wsUrl);
    this.nextId = 1;
    this.pending = new Map();
    this.events = new Map();
  }

  async connect() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(typeof ev.data === 'string' ? ev.data : ev.data.toString());
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method && this.events.has(msg.method)) {
        for (const fn of this.events.get(msg.method)) fn(msg.params);
      }
    });
  }

  send(method, params = {}) {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
    });
  }

  waitFor(method) {
    return new Promise((resolve) => {
      const list = this.events.get(method) || [];
      const handler = (params) => {
        this.events.set(
          method,
          (this.events.get(method) || []).filter((f) => f !== handler)
        );
        resolve(params);
      };
      list.push(handler);
      this.events.set(method, list);
    });
  }

  close() {
    this.ws.close();
  }
}

async function captureFramePng(cdp, t) {
  const evalRes = await cdp.send('Runtime.evaluate', {
    expression: `window.renderFrameDataUrl(${t.toFixed(5)})`,
    returnByValue: true,
  });
  const dataUrl = evalRes?.result?.value;
  if (typeof dataUrl === 'string' && dataUrl.startsWith('data:image/png;base64,')) {
    return Buffer.from(dataUrl.slice('data:image/png;base64,'.length), 'base64');
  }
  await cdp.send('Runtime.evaluate', { expression: `window.renderAt(${t.toFixed(5)})` });
  const { data } = await cdp.send('Page.captureScreenshot', { format: 'png' });
  return Buffer.from(data, 'base64');
}

async function renderGifFromChrome(cdp) {
  console.log(`Rendering ${GIF_FRAMES} lossless RGB PNG frames (${GIF_FPS} fps, ${GIF_WIDTH}x${GIF_HEIGHT}) -> ${OUT_GIF}`);
  const loadedGif = cdp.waitFor('Page.loadEventFired');
  await cdp.send('Page.navigate', { url: `${SCENE_URL}&nograin=1&duration=${DURATION_SEC}` });
  await loadedGif;
  await cdp.send('Runtime.evaluate', {
    expression: 'window.__PROMO_READY__ || Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 3000))])',
    awaitPromise: true,
  });

  const vf = [
    `[0:v]scale=${GIF_WIDTH}:${GIF_HEIGHT}:flags=lanczos,split[s0][s1]`,
    '[s0]palettegen=max_colors=128:stats_mode=diff[p]',
    '[s1][p]paletteuse=dither=none:diff_mode=rectangle',
  ].join(';');

  const gifProc = spawn(
    FFMPEG_BIN,
    [
      '-y',
      '-f', 'image2pipe',
      '-vcodec', 'png',
      '-r', String(GIF_FPS),
      '-i', '-',
      '-filter_complex', vf,
      '-loop', '0',
      OUT_GIF,
    ],
    { stdio: ['pipe', 'ignore', 'pipe'] }
  );

  let gifErr = '';
  let ffExited = false;
  gifProc.stderr.on('data', (d) => { gifErr += d.toString('utf8'); });
  gifProc.stdin.on('error', () => {});
  const exitPromise = new Promise((resolve, reject) => {
    gifProc.once('exit', (code) => {
      ffExited = true;
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg GIF encode failed (${code}):\n${gifErr}`));
    });
  });

  for (let frame = 0; frame < GIF_FRAMES; frame++) {
    if (ffExited) break;
    const t = (frame / (GIF_FRAMES - 1)) * DURATION_SEC;
    const buf = await captureFramePng(cdp, t);
    if (!gifProc.stdin.write(buf)) {
      await new Promise((res) => gifProc.stdin.once('drain', res));
    }
    if ((frame + 1) % 60 === 0) {
      console.log(`  captured GIF frame ${frame + 1}/${GIF_FRAMES}`);
    }
  }

  await gifProc.stdin.end();
  await exitPromise;
}

async function renderPosterFromChrome(cdp) {
  const buf = await captureFramePng(cdp, POSTER_SEC);
  await new Promise((resolve, reject) => {
    const ff = spawn(
      FFMPEG_BIN,
      ['-y', '-f', 'image2pipe', '-vcodec', 'png', '-i', '-', '-frames:v', '1', '-update', '1', '-q:v', '2', OUT_POSTER],
      { stdio: ['pipe', 'ignore', 'pipe'] }
    );
    let err = '';
    ff.stderr.on('data', (d) => { err += d.toString('utf8'); });
    ff.once('exit', (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg poster encode failed (${code}):\n${err}`));
    });
    ff.stdin.end(buf);
  });
}

async function main() {
  ensureDirs();
  const { proc: chromeProc, wsUrl } = await launchChrome();
  const cdp = new CdpClient(wsUrl);

  try {
    await cdp.connect();
    await cdp.send('Page.enable');
    await cdp.send('Runtime.enable');
    await cdp.send('Emulation.setDeviceMetricsOverride', {
      width: 1920,
      height: 1080,
      deviceScaleFactor: 1,
      mobile: false,
    });

    const loaded = cdp.waitFor('Page.loadEventFired');
    await cdp.send('Page.navigate', { url: `${SCENE_URL}&duration=${DURATION_SEC}` });
    await loaded;
    await cdp.send('Runtime.evaluate', {
      expression: 'window.__PROMO_READY__ || Promise.race([document.fonts.ready, new Promise((r) => setTimeout(r, 3000))])',
      awaitPromise: true,
    });

    if (STILLS_ONLY) {
      const keyframes = [
        ['00_loop_start.png', 0.00],
        ['01_gallery_opener.png', 1.80],
        ['01b_stack_entry.png', 4.10],
        ['02a_iso_exploded_latlon.png', 5.80],
        ['02b_iso_tripolar.png', 7.90],
        ['02c_iso_healpix.png', 10.50],
        ['03a_fused_compression.png', 12.30],
        ['03b_benchmarks.png', 15.80],
        ['04a_migration_cta.png', 19.40],
        ['04b_loop_end.png', 22.49],
      ];
      for (const [name, t] of keyframes) {
        const buf = await captureFramePng(cdp, t);
        const outPath = path.join(STILLS_DIR, name);
        fs.writeFileSync(outPath, buf);
        console.log(`Captured ${outPath} @ t=${t}s (${(buf.length / 1024).toFixed(1)} KiB)`);
      }
      return;
    }

    if (POSTER_ONLY) {
      await renderPosterFromChrome(cdp);
      const posterSize = (fs.statSync(OUT_POSTER).size / 1024).toFixed(1);
      console.log(`Done (--poster): ${OUT_POSTER} @ t=${POSTER_SEC}s (${posterSize} KiB)`);
      return;
    }

    if (GIF_ONLY) {
      await renderGifFromChrome(cdp);
      const gifSize = (fs.statSync(OUT_GIF).size / (1024 * 1024)).toFixed(2);
      console.log(`Done (--gif-only): regionmaskx-demo.gif=${gifSize} MiB`);
      return;
    }

    if (!fs.existsSync(DEFAULT_WAV)) {
      throw new Error(`Missing soundtrack WAV at ${DEFAULT_WAV}. Run gen_audio.py first.`);
    }

    console.log(`Rendering ${TOTAL_FRAMES} frames (${FPS} fps, ${DURATION_SEC}s) -> ${OUT_MP4}`);
    const ffmpegProc = spawn(
      FFMPEG_BIN,
      [
        '-y',
        '-f', 'image2pipe',
        '-vcodec', 'png',
        '-r', String(FPS),
        '-i', '-',
        '-i', DEFAULT_WAV,
        '-c:v', 'libx264',
        '-pix_fmt', 'yuv420p',
        '-crf', '21',
        '-preset', 'medium',
        '-movflags', '+faststart',
        '-c:a', 'aac',
        '-b:a', '192k',
        '-shortest',
        OUT_MP4,
      ],
      { stdio: ['pipe', 'ignore', 'pipe'] }
    );

    let ffErr = '';
    ffmpegProc.stderr.on('data', (d) => { ffErr += d.toString('utf8'); });

    for (let frame = 0; frame < TOTAL_FRAMES; frame++) {
      const t = (frame / TOTAL_FRAMES) * DURATION_SEC;
      const buf = await captureFramePng(cdp, t);
      if (!ffmpegProc.stdin.write(buf)) {
        await new Promise((res) => ffmpegProc.stdin.once('drain', res));
      }
      if ((frame + 1) % 300 === 0) {
        console.log(`  rendered ${frame + 1}/${TOTAL_FRAMES} frames`);
      }
    }

    ffmpegProc.stdin.end();
    await new Promise((resolve, reject) => {
      ffmpegProc.once('exit', (code) => {
        if (code === 0) resolve();
        else reject(new Error(`ffmpeg MP4 encode failed (${code}):\n${ffErr}`));
      });
    });

    if (!MP4_ONLY) {
      await renderGifFromChrome(cdp);
    }
    await renderPosterFromChrome(cdp);

    const mp4Size = (fs.statSync(OUT_MP4).size / (1024 * 1024)).toFixed(2);
    const gifInfo = fs.existsSync(OUT_GIF) ? `, regionmaskx-demo.gif=${(fs.statSync(OUT_GIF).size / (1024 * 1024)).toFixed(2)} MiB` : '';
    const posterInfo = fs.existsSync(OUT_POSTER) ? `, regionmaskx-promo-poster.jpg=${(fs.statSync(OUT_POSTER).size / 1024).toFixed(1)} KiB` : '';
    console.log(`Done: regionmaskx-promo.mp4=${mp4Size} MiB${gifInfo}${posterInfo}`);
  } finally {
    cdp.close();
    chromeProc.kill('SIGTERM');
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
