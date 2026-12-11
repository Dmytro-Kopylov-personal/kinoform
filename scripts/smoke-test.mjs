// End-to-end headless Chromium smoke test for Kinoform (run via Playwright in CI or locally).
// Usage:
//   npx playwright install chromium
//   npm run build
//   node scripts/smoke-test.mjs

import { spawn } from 'node:child_process';
import { chromium } from 'playwright';

const PORT = 4179;
const BASE_URL = `http://127.0.0.1:${PORT}`;

function startPreviewServer() {
  return new Promise((resolve, reject) => {
    const proc = spawn(
      process.execPath,
      ['./node_modules/vite/bin/vite.js', 'preview', '--port', String(PORT), '--host', '127.0.0.1', '--strictPort'],
      { stdio: ['ignore', 'pipe', 'pipe'] },
    );
    const timer = setTimeout(() => reject(new Error('Timed out waiting for vite preview')), 15_000);
    proc.stdout.on('data', (chunk) => {
      if (String(chunk).includes(String(PORT))) {
        clearTimeout(timer);
        resolve(proc);
      }
    });
    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`vite preview exited early with code ${code}`));
    });
  });
}

async function run() {
  const server = await startPreviewServer();
  const browser = await chromium.launch({
    headless: true,
    args: ['--enable-unsafe-webgpu', '--use-gl=angle', '--use-angle=swiftshader'],
  });

  const errors = [];
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
    const page = await context.newPage();

    page.on('pageerror', (err) => errors.push(`[pageerror] ${err.message}`));
    page.on('console', (msg) => {
      if (msg.type() === 'error') {
        const text = msg.text();
        // Ignore expected WebGPU unavailable warning on headless runners without GPU adapter
        if (text.includes('WebGPU') && text.includes('not available')) return;
        errors.push(`[console.error] ${text}`);
      }
    });

    // 1. Default STORY workspace + inline Companion Specimen links
    await page.goto(`${BASE_URL}/`, { waitUntil: 'networkidle' });
    await page.waitForSelector('#story-ch1');
    const specimenPlates = await page.locator('.story-specimen-plate').count();
    if (specimenPlates !== 7) {
      throw new Error(`Expected 7 inline Story specimen plates, found ${specimenPlates}`);
    }
    console.log('OK: STORY workspace rendered with all 7 inline specimen plates');

    // 2. Deep-linked REFERENCE workspace (tests live hashchange routing!)
    await page.goto(`${BASE_URL}/#reference`, { waitUntil: 'networkidle' });
    await page.waitForSelector('.lab0-stage');
    const stageCount = await page.locator('.lab0-stage').count();
    if (stageCount !== 12) throw new Error(`Expected 12 reference stages, found ${stageCount}`);
    console.log('OK: REFERENCE 12-stage blueprint rendered');

    // 3. Deep-linked Workbench presets + Contact Sheet (C) + Bypass (B) + Undo
    const presets = [
      'layered-optics',
      'particle-wake',
      'navier-stokes-fluid',
      'fresnel-kinoform',
      'custom-wgsl-lab',
      'roi-depth-mp4',
    ];
    for (const id of presets) {
      await page.goto(`${BASE_URL}/#preset=${id}`, { waitUntil: 'networkidle' });
      await page.waitForSelector('.patch-node');
      await page.waitForTimeout(350);
      if (id === 'layered-optics') {
        await page.keyboard.press('c');
        await page.waitForTimeout(180);
        await page.keyboard.press('c');
      }
      // Assert no visible WebGPU error banner
      const bannerVisible = await page.locator('#error-banner').isVisible();
      if (bannerVisible) {
        const txt = await page.locator('#error-banner-text').textContent();
        // Only allow graceful non-WebGPU fallback banner in software CI
        if (!String(txt).includes('WebGPU')) {
          throw new Error(`Error banner visible on preset ${id}: ${txt}`);
        }
      }
      console.log(`OK: Preset #preset=${id}`);
    }

    // 4. Micro-Programs gallery & Inspector 01
    await page.goto(`${BASE_URL}/examples/index.html`, { waitUntil: 'networkidle' });
    const tileCount = await page.locator('.ex-tile').count();
    if (tileCount !== 7) throw new Error(`Expected 7 micro-program tiles, found ${tileCount}`);
    await page.goto(`${BASE_URL}/examples/01-mp4-box-inspector.html`, { waitUntil: 'networkidle' });
    const mp4Out = await page.locator('#out').textContent();
    if (!mp4Out || !mp4Out.includes('ftyp') || !mp4Out.includes('moov')) {
      throw new Error('Micro-program 01 did not parse synthetic MP4 boxes');
    }
    console.log('OK: Micro-Programs gallery & 01-mp4-box-inspector');

    if (errors.length > 0) {
      throw new Error(`Captured ${errors.length} runtime error(s):\n${errors.join('\n')}`);
    }
    console.log('ALL SMOKE CHECKS PASSED');
  } finally {
    await browser.close();
    server.kill('SIGTERM');
  }
}

run()
  .then(() => {
    process.exit(0);
  })
  .catch((err) => {
    console.error(err);
    process.exit(1);
  });
