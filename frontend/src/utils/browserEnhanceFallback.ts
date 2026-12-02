import { ExportFormat } from '../types/studio';
import { canvasToBlobAsync, clampCanvasDimensions } from './canvasExport';
import { loadImageAsset } from './imageLoader';

export interface BrowserEnhanceOptions {
  file: File;
  scale: 1 | 2 | 4;
  mode: 'natural' | 'portrait' | 'detail';
  denoise: number;     // 0..1
  sharpen: number;     // 0..1
  naturalness: number; // 0..1
  faceProtect: boolean;
  outputFormat: ExportFormat;
  jpegQuality: number;
  onProgress?: (pct: number) => void;
  signal?: AbortSignal;
}

export interface BrowserEnhanceResult {
  blob: Blob;
  width: number;
  height: number;
  engineUsed: string;
  processMs: number;
}

/** Height (in output pixels) of one horizontal processing strip. */
const STRIP_HEIGHT = 256;
/** Extra rows read above/below each strip so the blur has valid neighbours at strip seams. */
const STRIP_HALO = 4;

function yieldToMain(): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function releaseCanvas(canvas: HTMLCanvasElement | null): void {
  if (!canvas) return;
  canvas.width = 1;
  canvas.height = 1;
}

function throwIfAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw new DOMException('İşlem iptal edildi.', 'AbortError');
  }
}

/**
 * Pure-JS separable box blur (horizontal + vertical) of the RGB channels of a strip.
 * Edges are clamped. `tmp` and `dst` must be the same size as `src` (w*h*4). Alpha is ignored.
 */
function boxBlurRGB(
  src: Uint8ClampedArray,
  tmp: Uint8ClampedArray,
  dst: Uint8ClampedArray,
  w: number,
  h: number,
  r: number
): void {
  const win = 2 * r + 1;
  const rowStride = w * 4;

  // Horizontal pass: src -> tmp
  for (let y = 0; y < h; y++) {
    const base = y * rowStride;
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      for (let i = -r; i <= r; i++) {
        const xi = i < 0 ? 0 : i >= w ? w - 1 : i;
        sum += src[base + xi * 4 + c];
      }
      for (let x = 0; x < w; x++) {
        tmp[base + x * 4 + c] = (sum / win + 0.5) | 0;
        const addX = x + r + 1 >= w ? w - 1 : x + r + 1;
        const subX = x - r < 0 ? 0 : x - r;
        sum += src[base + addX * 4 + c] - src[base + subX * 4 + c];
      }
    }
  }

  // Vertical pass: tmp -> dst
  for (let x = 0; x < w; x++) {
    const colBase = x * 4;
    for (let c = 0; c < 3; c++) {
      let sum = 0;
      for (let i = -r; i <= r; i++) {
        const yi = i < 0 ? 0 : i >= h ? h - 1 : i;
        sum += tmp[yi * rowStride + colBase + c];
      }
      for (let y = 0; y < h; y++) {
        dst[y * rowStride + colBase + c] = (sum / win + 0.5) | 0;
        const addY = y + r + 1 >= h ? h - 1 : y + r + 1;
        const subY = y - r < 0 ? 0 : y - r;
        sum += tmp[addY * rowStride + colBase + c] - tmp[subY * rowStride + colBase + c];
      }
    }
  }
}

/**
 * High-naturalness browser-side fallback enhancer, ONLY used when the local Python service is
 * truly offline. Performs high-quality progressive upscaling followed by a pure-CPU strip
 * pipeline (256 px strips, separable JS blur, no GPU `ctx.filter`, no full-frame `getImageData`):
 * chroma/luma gentle denoising, skin-tone protection (YCbCr mask when `faceProtect` is enabled)
 * and halo-clamped luminance unsharp masking blended according to `naturalness`.
 * Peak extra memory is a few strip-sized buffers, so GPU context loss / ImageData OOM cannot occur.
 */
export async function enhanceImageInBrowserFallback(
  opts: BrowserEnhanceOptions
): Promise<BrowserEnhanceResult> {
  const t0 = performance.now();
  opts.onProgress?.(10);
  throwIfAborted(opts.signal);

  const asset = await loadImageAsset(opts.file, { skipBitmap: true });
  let curCanvas: HTMLCanvasElement | null = null;
  try {
    // Cap browser fallback max pixels to ~16MP so the JS pixel loop stays fast and responsive
    const rawTargetW = asset.width * opts.scale;
    const rawTargetH = asset.height * opts.scale;
    let { width: outW, height: outH } = clampCanvasDimensions(rawTargetW, rawTargetH);
    const maxFallbackPixels = 16_777_216; // 4096x4096
    if (outW * outH > maxFallbackPixels) {
      const r = Math.sqrt(maxFallbackPixels / (outW * outH));
      outW = Math.max(16, Math.round(outW * r));
      outH = Math.max(16, Math.round(outH * r));
    }

    // Progressive step-upscale (2x steps) with high quality interpolation.
    // All canvases are CPU-backed (willReadFrequently) and released as soon as they are superseded.
    curCanvas = document.createElement('canvas');
    curCanvas.width = asset.width;
    curCanvas.height = asset.height;
    const initCtx = curCanvas.getContext('2d', { willReadFrequently: true });
    if (!initCtx) throw new Error('Canvas bağlamı açılamadı.');
    initCtx.imageSmoothingEnabled = true;
    initCtx.imageSmoothingQuality = 'high';
    initCtx.drawImage(asset.drawable, 0, 0, asset.width, asset.height);

    while (curCanvas.width * 1.8 < outW) {
      throwIfAborted(opts.signal);
      const stepW = Math.min(outW, curCanvas.width * 2);
      const stepH = Math.min(outH, curCanvas.height * 2);
      const nextCanvas = document.createElement('canvas');
      nextCanvas.width = stepW;
      nextCanvas.height = stepH;
      const nctx = nextCanvas.getContext('2d', { willReadFrequently: true });
      if (!nctx) {
        releaseCanvas(nextCanvas);
        break;
      }
      nctx.imageSmoothingEnabled = true;
      nctx.imageSmoothingQuality = 'high';
      nctx.drawImage(curCanvas, 0, 0, stepW, stepH);
      releaseCanvas(curCanvas);
      curCanvas = nextCanvas;
      await yieldToMain();
    }

    if (curCanvas.width !== outW || curCanvas.height !== outH) {
      const finalCanvas = document.createElement('canvas');
      finalCanvas.width = outW;
      finalCanvas.height = outH;
      const fctx = finalCanvas.getContext('2d', { willReadFrequently: true });
      if (!fctx) {
        releaseCanvas(finalCanvas);
        throw new Error('Hedef Canvas oluşturulamadı.');
      }
      fctx.imageSmoothingEnabled = true;
      fctx.imageSmoothingQuality = 'high';
      fctx.drawImage(curCanvas, 0, 0, outW, outH);
      releaseCanvas(curCanvas);
      curCanvas = finalCanvas;
    }

    opts.onProgress?.(35);
    await yieldToMain();

    const ctx = curCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Canvas bağlamı açılamadı.');

    // Calibrate strengths so output NEVER looks artificial/over-sharpened
    const blurRadius = opts.scale >= 4 ? 2 : 1;
    const modeBoost = opts.mode === 'detail' ? 1.25 : opts.mode === 'portrait' ? 0.75 : 1.0;
    const naturalBlend = Math.max(0, Math.min(1, opts.naturalness));
    // Higher naturalness reduces harsh sharpening and keeps organic grain
    const effectiveSharp = opts.sharpen * modeBoost * (1.15 - naturalBlend * 0.65) * 1.35;
    const effectiveDenoise = opts.denoise * (1.0 - naturalBlend * 0.35) * 0.65;
    const keepOrigWeight = naturalBlend * 0.35;
    const mixWeight = 1 - keepOrigWeight;
    const chromaMix = effectiveDenoise * 0.55;
    const rowBytes = outW * 4;

    // Original (unprocessed) rows kept from the previous strip so the next strip's top halo is
    // never contaminated by already-enhanced pixels.
    let prevTail: Uint8ClampedArray | null = null;

    for (let y0 = 0; y0 < outH; y0 += STRIP_HEIGHT) {
      throwIfAborted(opts.signal);
      const y1 = Math.min(outH, y0 + STRIP_HEIGHT);
      const readTop = Math.max(0, y0 - STRIP_HALO);
      const readBottom = Math.min(outH, y1 + STRIP_HALO);
      const readH = readBottom - readTop;
      const coreOffsetRows = y0 - readTop;
      const coreRows = y1 - y0;

      const stripImg = ctx.getImageData(0, readTop, outW, readH);
      const src = stripImg.data;

      if (prevTail && coreOffsetRows > 0) {
        src.set(prevTail.subarray(prevTail.length - coreOffsetRows * rowBytes), 0);
      }
      // Keep a pristine copy of this strip's last halo rows for the next strip.
      const tailRows = Math.min(STRIP_HALO, coreRows);
      const tailStart = (coreOffsetRows + coreRows - tailRows) * rowBytes;
      prevTail = src.slice(tailStart, tailStart + tailRows * rowBytes);

      const tmp = new Uint8ClampedArray(src.length);
      const blr = new Uint8ClampedArray(src.length);
      boxBlurRGB(src, tmp, blr, outW, readH, blurRadius);

      const outImg = ctx.createImageData(outW, coreRows);
      const dst = outImg.data;
      const coreStartPx = coreOffsetRows * outW;
      const corePixels = coreRows * outW;

      for (let p = 0; p < corePixels; p++) {
        const dIdx = p * 4;
        const idx = (coreStartPx + p) * 4;
        const r = src[idx];
        const g = src[idx + 1];
        const b = src[idx + 2];

        const br = blr[idx];
        const bg = blr[idx + 1];
        const bb = blr[idx + 2];

        // Luminance difference (detail layer)
        const lumOrig = 0.299 * r + 0.587 * g + 0.114 * b;
        const lumBlur = 0.299 * br + 0.587 * bg + 0.114 * bb;
        const diff = lumOrig - lumBlur;
        const absDiff = Math.abs(diff);

        // Skin tone detection in YCbCr space to protect skin texture from harshness
        let skinAttenuation = 1.0;
        if (opts.faceProtect) {
          const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
          const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
          if (lumOrig > 45 && cb >= 77 && cb <= 127 && cr >= 133 && cr <= 173) {
            skinAttenuation = opts.mode === 'portrait' ? 0.55 : 0.72; // gentle: faces still sharpen visibly
          }
        }

        let deltaLum = 0;
        if (absDiff < 5.5 && effectiveDenoise > 0) {
          // Low-amplitude noise smoothing while retaining natural micro-grain
          deltaLum = -diff * effectiveDenoise;
        } else if (effectiveSharp > 0) {
          // Halo-clamped edge-aware detail boost (cap max overshoot at ±18 levels!)
          const rawBoost = diff * effectiveSharp * skinAttenuation;
          deltaLum = Math.max(-18, Math.min(18, rawBoost));
        }

        // Chroma denoise (smooth color blotches slightly more than luma, keep luminance)
        const lumKeep = (lumOrig - lumBlur) * chromaMix;
        const baseR = r + (br - r) * chromaMix + lumKeep;
        const baseG = g + (bg - g) * chromaMix + lumKeep;
        const baseB = b + (bb - b) * chromaMix + lumKeep;

        // Blend enhanced with pure bicubic base weighted softly by naturalness
        dst[dIdx] = Math.max(0, Math.min(255, Math.round((baseR + deltaLum) * mixWeight + r * keepOrigWeight)));
        dst[dIdx + 1] = Math.max(0, Math.min(255, Math.round((baseG + deltaLum) * mixWeight + g * keepOrigWeight)));
        dst[dIdx + 2] = Math.max(0, Math.min(255, Math.round((baseB + deltaLum) * mixWeight + b * keepOrigWeight)));
        dst[dIdx + 3] = src[idx + 3];
      }

      ctx.putImageData(outImg, 0, y0);

      opts.onProgress?.(35 + Math.round((y1 / outH) * 53));
      await yieldToMain();
    }

    opts.onProgress?.(94);
    throwIfAborted(opts.signal);

    const blob = await canvasToBlobAsync(curCanvas, opts.outputFormat, opts.jpegQuality);
    opts.onProgress?.(100);

    return {
      blob,
      width: outW,
      height: outH,
      engineUsed: 'Tarayıcı İçi Doğal Motor (Çevrimdışı Yedek)',
      processMs: Math.round(performance.now() - t0),
    };
  } finally {
    releaseCanvas(curCanvas);
    asset.dispose();
  }
}
