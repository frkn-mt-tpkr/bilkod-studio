import { ColorAdjustments, ExportFormat, FontWeightValue, TextLayer } from '../types/studio';
import { buildCanvasFontString, ensureFontReadyForCanvas } from './fontStore';

export const MAX_CANVAS_DIMENSION = 8192;
export const MAX_CANVAS_PIXELS = 67_108_864; // 64 MP

let sharedMeasureCanvas: HTMLCanvasElement | null = null;

function getMeasureContext(): CanvasRenderingContext2D {
  if (!sharedMeasureCanvas) {
    sharedMeasureCanvas = document.createElement('canvas');
    sharedMeasureCanvas.width = 64;
    sharedMeasureCanvas.height = 64;
  }
  const ctx = sharedMeasureCanvas.getContext('2d');
  if (!ctx) {
    throw new Error('2D Canvas bağlamı oluşturulamadı.');
  }
  return ctx;
}

export function clampCanvasDimensions(
  requestedW: number,
  requestedH: number
): { width: number; height: number; clamped: boolean } {
  let w = Math.max(16, Math.round(requestedW));
  let h = Math.max(16, Math.round(requestedH));
  let clamped = false;

  if (w > MAX_CANVAS_DIMENSION || h > MAX_CANVAS_DIMENSION) {
    const ratio = Math.min(MAX_CANVAS_DIMENSION / w, MAX_CANVAS_DIMENSION / h);
    w = Math.max(16, Math.round(w * ratio));
    h = Math.max(16, Math.round(h * ratio));
    clamped = true;
  }

  if (w * h > MAX_CANVAS_PIXELS) {
    const ratio = Math.sqrt(MAX_CANVAS_PIXELS / (w * h));
    w = Math.max(16, Math.round(w * ratio));
    h = Math.max(16, Math.round(h * ratio));
    clamped = true;
  }

  return { width: w, height: h, clamped };
}

/**
 * Multi-step progressive 0.5x downscaling when shrinking an image by >2x
 * to prevent bilinear aliasing / stair-stepping on high-MP photos.
 */
export function prepareHighQualitySource(
  source: ImageBitmap | HTMLImageElement | HTMLCanvasElement,
  srcW: number,
  srcH: number,
  approxDestW: number,
  approxDestH: number
): { drawable: ImageBitmap | HTMLImageElement | HTMLCanvasElement; width: number; height: number } {
  const scaleRatio = Math.max(approxDestW / Math.max(1, srcW), approxDestH / Math.max(1, srcH));
  if (scaleRatio >= 0.5 || srcW <= 64 || srcH <= 64) {
    return { drawable: source, width: srcW, height: srcH };
  }

  let curW = srcW;
  let curH = srcH;
  let curDrawable: ImageBitmap | HTMLImageElement | HTMLCanvasElement = source;

  // Halve as long as the next step stays at/above the target so the final draw only ever downscales
  // (never upscales a too-small step, which would blur); a tight margin keeps the last step the sharpest.
  while (curW * 0.5 >= approxDestW && curH * 0.5 >= approxDestH && curW > 128 && curH > 128) {
    const nextW = Math.max(64, Math.round(curW * 0.5));
    const nextH = Math.max(64, Math.round(curH * 0.5));
    const stepCanvas = document.createElement('canvas');
    stepCanvas.width = nextW;
    stepCanvas.height = nextH;
    const sctx = stepCanvas.getContext('2d');
    if (!sctx) break;
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = 'high';
    sctx.drawImage(curDrawable, 0, 0, nextW, nextH);
    curDrawable = stepCanvas;
    curW = nextW;
    curH = nextH;
  }

  return { drawable: curDrawable, width: curW, height: curH };
}

/**
 * Splits a string into grapheme clusters safely so emojis / Turkish accented characters never break mid-surrogate.
 */
function splitGraphemes(word: string): string[] {
  if (typeof Intl !== 'undefined' && 'Segmenter' in Intl) {
    try {
      const SegmenterCtor = (Intl as unknown as {
        Segmenter: new (locale: string, opts: { granularity: 'grapheme' }) => {
          segment: (s: string) => Iterable<{ segment: string }>;
        };
      }).Segmenter;
      const seg = new SegmenterCtor('tr', { granularity: 'grapheme' });
      return Array.from(seg.segment(word), (x) => x.segment);
    } catch {
      // Fallback to Array.from
    }
  }
  return Array.from(word);
}

/**
 * Word-wraps text in logical canvas coordinate space, respecting `\n` and breaking overly long tokens cleanly.
 */
export function wrapTextLines(
  ctx: CanvasRenderingContext2D,
  rawText: string,
  maxWidth: number
): string[] {
  const normalized = rawText.replace(/\r\n/g, '\n');
  if (!normalized.trim()) {
    return [];
  }

  const safeMaxW = Math.max(40, maxWidth);
  const paragraphs = normalized.split('\n');
  const resultLines: string[] = [];

  for (const para of paragraphs) {
    if (para.length === 0) {
      resultLines.push('');
      continue;
    }

    const words = para.split(/\s+/).filter((w) => w.length > 0);
    if (words.length === 0) {
      resultLines.push('');
      continue;
    }

    let currentLine = '';

    for (const word of words) {
      const wordWidth = ctx.measureText(word).width;

      // If single unbroken word exceeds maxWidth, break character-by-character safely
      if (wordWidth > safeMaxW) {
        if (currentLine) {
          resultLines.push(currentLine);
          currentLine = '';
        }
        const chars = splitGraphemes(word);
        let chunk = '';
        for (const ch of chars) {
          const testChunk = chunk + ch;
          if (chunk && ctx.measureText(testChunk).width > safeMaxW) {
            resultLines.push(chunk);
            chunk = ch;
          } else {
            chunk = testChunk;
          }
        }
        currentLine = chunk;
        continue;
      }

      const candidate = currentLine ? `${currentLine} ${word}` : word;
      if (currentLine && ctx.measureText(candidate).width > safeMaxW) {
        resultLines.push(currentLine);
        currentLine = word;
      } else {
        currentLine = candidate;
      }
    }

    if (currentLine) {
      resultLines.push(currentLine);
    }
  }

  return resultLines;
}

export interface AutoFitTextOptions {
  text: string;
  maxWidth: number;
  maxHeight: number;
  preferredFontSize: number;
  minFontSize?: number;
  fontWeight: FontWeightValue;
  fontFamily: string;
  lineHeight: number;
}

export interface AutoFitTextResult {
  lines: string[];
  fontSize: number;
  lineHeightPx: number;
  totalHeight: number;
}

/**
 * Computes auto-fitted fontSize and wrapped lines in logical coordinate space (e.g. 1080x1920)
 * so preview and full-res export always produce the exact same line breaks.
 */
export function computeAutoFitText(opts: AutoFitTextOptions): AutoFitTextResult {
  const mctx = getMeasureContext();
  const minSize = Math.max(14, opts.minFontSize ?? 22);
  const startSize = Math.max(minSize, Math.round(opts.preferredFontSize));
  const safeMaxW = Math.max(60, opts.maxWidth);
  const safeMaxH = Math.max(36, opts.maxHeight);

  if (!opts.text.trim()) {
    return {
      lines: [],
      fontSize: startSize,
      lineHeightPx: startSize * opts.lineHeight,
      totalHeight: 0,
    };
  }

  let chosenSize = minSize;
  let chosenLines: string[] = [];

  for (let size = startSize; size >= minSize; size -= 2) {
    mctx.font = buildCanvasFontString(opts.fontWeight, size, opts.fontFamily);
    const lines = wrapTextLines(mctx, opts.text, safeMaxW);
    const lineHeightPx = size * opts.lineHeight;
    const totalHeight = lines.length * lineHeightPx;

    chosenSize = size;
    chosenLines = lines;

    if (totalHeight <= safeMaxH) {
      return {
        lines,
        fontSize: size,
        lineHeightPx,
        totalHeight,
      };
    }
  }

  // Try exact minSize if step skipped it
  mctx.font = buildCanvasFontString(opts.fontWeight, minSize, opts.fontFamily);
  chosenSize = minSize;
  chosenLines = wrapTextLines(mctx, opts.text, safeMaxW);
  const minLineH = minSize * opts.lineHeight;
  const maxVisibleLines = Math.max(1, Math.floor(safeMaxH / minLineH));

  if (chosenLines.length > maxVisibleLines) {
    const truncated = chosenLines.slice(0, maxVisibleLines);
    let last = truncated[maxVisibleLines - 1].trimEnd();
    const chars = splitGraphemes(last);
    while (chars.length > 0 && mctx.measureText(`${chars.join('')}…`).width > safeMaxW) {
      chars.pop();
    }
    last = `${chars.join('').trimEnd()}…`;
    truncated[maxVisibleLines - 1] = last;
    chosenLines = truncated;
  }

  return {
    lines: chosenLines,
    fontSize: chosenSize,
    lineHeightPx: minLineH,
    totalHeight: chosenLines.length * minLineH,
  };
}

export interface TextLayerBoundingBox {
  x: number; // Logical top-left X
  y: number; // Logical top-left Y
  width: number;
  height: number;
  lines: string[];
  lineHeightPx: number;
}

export function measureTextLayerBounds(layer: TextLayer): TextLayerBoundingBox {
  const mctx = getMeasureContext();
  mctx.font = buildCanvasFontString(layer.fontWeight, layer.fontSize, layer.fontFamily);
  const lines = wrapTextLines(mctx, layer.text, layer.maxWidth);
  const lineHeightPx = layer.fontSize * layer.lineHeight;

  if (lines.length === 0) {
    const emptyW = 160;
    const emptyH = layer.fontSize * 1.3;
    const leftX =
      layer.align === 'center'
        ? layer.x - emptyW / 2
        : layer.align === 'right'
        ? layer.x - emptyW
        : layer.x;
    return {
      x: leftX,
      y: layer.y - emptyH / 2,
      width: emptyW,
      height: emptyH,
      lines: [],
      lineHeightPx,
    };
  }

  let widest = 40;
  for (const ln of lines) {
    const w = mctx.measureText(ln || ' ').width;
    if (w > widest) widest = w;
  }

  const pad = layer.bgEnabled ? layer.bgPadding : Math.max(10, layer.strokeWidth + 8);
  const boxW = widest + pad * 2;
  const textBlockH = lines.length * lineHeightPx;
  const boxH = textBlockH + pad * 2;

  let boxX = layer.x - pad;
  if (layer.align === 'center') {
    boxX = layer.x - boxW / 2;
  } else if (layer.align === 'right') {
    boxX = layer.x - widest - pad;
  }

  const boxY = layer.y - textBlockH / 2 - pad;

  return {
    x: boxX,
    y: boxY,
    width: boxW,
    height: boxH,
    lines,
    lineHeightPx,
  };
}

export function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const radius = Math.max(0, Math.min(r, w / 2, h / 2));
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + w, y, x + w, y + h, radius);
  ctx.arcTo(x + w, y + h, x, y + h, radius);
  ctx.arcTo(x, y + h, x, y, radius);
  ctx.arcTo(x, y, x + w, y, radius);
  ctx.closePath();
}

export function hexToRgba(hex: string, alpha: number): string {
  const clean = hex.replace('#', '').trim();
  let r = 0;
  let g = 0;
  let b = 0;
  if (clean.length === 3) {
    r = parseInt(clean[0] + clean[0], 16) || 0;
    g = parseInt(clean[1] + clean[1], 16) || 0;
    b = parseInt(clean[2] + clean[2], 16) || 0;
  } else if (clean.length >= 6) {
    r = parseInt(clean.slice(0, 2), 16) || 0;
    g = parseInt(clean.slice(2, 4), 16) || 0;
    b = parseInt(clean.slice(4, 6), 16) || 0;
  }
  const clampedAlpha = Math.max(0, Math.min(1, alpha));
  return `rgba(${r}, ${g}, ${b}, ${clampedAlpha})`;
}

/**
 * Draws a rich TextLayer onto `ctx`. `scale` maps logical units to physical export/preview pixels
 * (usually `scale = canvas.width / logicalWidth`, so 1.0 when canvas matches logical dimensions).
 */
export function drawTextLayer(
  ctx: CanvasRenderingContext2D,
  layer: TextLayer,
  scale = 1
): void {
  if (!layer.text.trim()) return;

  const bounds = measureTextLayerBounds(layer);
  if (bounds.lines.length === 0) return;

  ctx.save();

  // Optional background pill / card behind text
  if (layer.bgEnabled && layer.bgOpacity > 0) {
    drawRoundedRectPath(
      ctx,
      bounds.x * scale,
      bounds.y * scale,
      bounds.width * scale,
      bounds.height * scale,
      layer.bgRadius * scale
    );
    ctx.fillStyle = hexToRgba(layer.bgColor, layer.bgOpacity);
    ctx.fill();
  }

  ctx.font = buildCanvasFontString(
    layer.fontWeight,
    layer.fontSize * scale,
    layer.fontFamily
  );
  ctx.textAlign = layer.align;
  ctx.textBaseline = 'middle';
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.miterLimit = 2;

  const totalTextH = bounds.lines.length * bounds.lineHeightPx;
  const startCenterY = layer.y - totalTextH / 2 + bounds.lineHeightPx / 2;

  const hasStroke = layer.strokeWidth > 0;
  const hasShadow = layer.shadowBlur > 0 || layer.shadowOffsetX !== 0 || layer.shadowOffsetY !== 0;

  for (let i = 0; i < bounds.lines.length; i++) {
    const line = bounds.lines[i];
    if (!line) continue;
    const drawX = layer.x * scale;
    const drawY = (startCenterY + i * bounds.lineHeightPx) * scale;

    if (hasStroke) {
      // Apply shadow on the outer stroke silhouette first so fill doesn't cast shadow over stroke
      if (hasShadow) {
        ctx.shadowColor = layer.shadowColor;
        ctx.shadowBlur = layer.shadowBlur * scale;
        ctx.shadowOffsetX = layer.shadowOffsetX * scale;
        ctx.shadowOffsetY = layer.shadowOffsetY * scale;
      } else {
        ctx.shadowColor = 'transparent';
        ctx.shadowBlur = 0;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 0;
      }

      ctx.strokeStyle = layer.strokeColor;
      // 2x width because half goes inward (covered by fillText) -> paint-order: stroke fill!
      // Floor at ~1px so thin outlines stay visible and look identical between preview and full-res export.
      ctx.lineWidth = Math.max(1, layer.strokeWidth * 2 * scale);
      ctx.strokeText(line, drawX, drawY);

      // Clear shadow before fillText
      ctx.shadowColor = 'transparent';
      ctx.shadowBlur = 0;
      ctx.shadowOffsetX = 0;
      ctx.shadowOffsetY = 0;
      ctx.fillStyle = layer.color;
      ctx.fillText(line, drawX, drawY);
    } else {
      if (hasShadow) {
        ctx.shadowColor = layer.shadowColor;
        ctx.shadowBlur = layer.shadowBlur * scale;
        ctx.shadowOffsetX = layer.shadowOffsetX * scale;
        ctx.shadowOffsetY = layer.shadowOffsetY * scale;
      } else {
        ctx.shadowColor = 'transparent';
        ctx.shadowBlur = 0;
        ctx.shadowOffsetX = 0;
        ctx.shadowOffsetY = 0;
      }
      ctx.fillStyle = layer.color;
      ctx.fillText(line, drawX, drawY);
    }
  }

  ctx.restore();
}

/**
 * Applies real-time Brightness, Contrast, Saturation, Warmth, Darken, and Vignette
 * cleanly around a base image drawing callback.
 */
export function renderAdjustedBackdrop(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  adjustments: ColorAdjustments,
  drawImageFn: (targetCtx: CanvasRenderingContext2D) => void
): void {
  ctx.save();

  const b = Math.max(15, 100 + adjustments.brightness * 0.75);
  const c = Math.max(20, 100 + adjustments.contrast * 0.8);
  const s = Math.max(0, 100 + adjustments.saturation);

  const needsFilter =
    adjustments.brightness !== 0 ||
    adjustments.contrast !== 0 ||
    adjustments.saturation !== 0;

  if (needsFilter && 'filter' in ctx) {
    ctx.filter = `brightness(${b}%) contrast(${c}%) saturate(${s}%)`;
  }

  drawImageFn(ctx);
  ctx.filter = 'none';

  // Photographic Warmth (amber vs cool-blue soft-light balance). A slightly sub-linear (pow 0.85)
  // response makes small nudges perceptually accurate while keeping strong values from clipping/muddying.
  if (adjustments.warmth !== 0) {
    const linear = Math.min(1, Math.abs(adjustments.warmth) / 100);
    const strength = Math.pow(linear, 0.85);
    ctx.save();
    ctx.globalCompositeOperation = 'soft-light';
    ctx.fillStyle =
      adjustments.warmth > 0
        ? `rgba(255, 156, 62, ${(strength * 0.52).toFixed(3)})`
        : `rgba(62, 156, 255, ${(strength * 0.52).toFixed(3)})`;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();
  }

  // Overall subtle darken veil
  if (adjustments.darken > 0) {
    ctx.fillStyle = `rgba(0, 0, 0, ${((adjustments.darken / 100) * 0.85).toFixed(3)})`;
    ctx.fillRect(0, 0, width, height);
  }

  // Smooth photographic radial vignette
  if (adjustments.vignette > 0) {
    const cx = width / 2;
    const cy = height / 2;
    const innerR = Math.min(width, height) * 0.28;
    const outerR = Math.hypot(cx, cy) * 1.04;
    const grad = ctx.createRadialGradient(cx, cy, innerR, cx, cy, outerR);
    const maxAlpha = (adjustments.vignette / 100) * 0.84;
    // Extra intermediate stops smooth the falloff and suppress visible banding on large gradients.
    grad.addColorStop(0, 'rgba(0, 0, 0, 0)');
    grad.addColorStop(0.4, `rgba(0, 0, 0, ${(maxAlpha * 0.12).toFixed(3)})`);
    grad.addColorStop(0.7, `rgba(0, 0, 0, ${(maxAlpha * 0.42).toFixed(3)})`);
    grad.addColorStop(1, `rgba(0, 0, 0, ${maxAlpha.toFixed(3)})`);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);
  }

  ctx.restore();
}

/**
 * Ensures all fonts referenced by text layers are loaded before final export draw.
 */
export async function ensureLayersFontsLoaded(layers: Pick<TextLayer, 'fontFamily' | 'fontWeight' | 'fontSize'>[]): Promise<void> {
  await Promise.allSettled(
    layers.map((l) => ensureFontReadyForCanvas(l.fontFamily, l.fontWeight, l.fontSize))
  );
  if (typeof document !== 'undefined' && document.fonts) {
    await document.fonts.ready;
  }
}

export function canvasToBlobAsync(
  canvas: HTMLCanvasElement,
  format: ExportFormat,
  jpegQualityPercent = 92
): Promise<Blob> {
  const mime = format === 'jpeg' ? 'image/jpeg' : 'image/png';
  const q = Math.max(0.1, Math.min(1, jpegQualityPercent / 100));
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error('Görsel dışa aktarılamadı (Canvas toBlob hatası).'));
          return;
        }
        resolve(blob);
      },
      mime,
      format === 'jpeg' ? q : undefined
    );
  });
}

export function triggerBlobDownload(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}

export async function canvasToFile(
  canvas: HTMLCanvasElement,
  baseName: string,
  format: ExportFormat = 'png',
  jpegQualityPercent = 94
): Promise<File> {
  const blob = await canvasToBlobAsync(canvas, format, jpegQualityPercent);
  const ext = format === 'jpeg' ? 'jpg' : 'png';
  const filename = `${baseName}.${ext}`;
  return new File([blob], filename, { type: blob.type });
}
