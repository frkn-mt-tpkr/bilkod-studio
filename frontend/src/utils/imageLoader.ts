export interface LoadedImageAsset {
  id: string;
  file: File;
  name: string;
  width: number;
  height: number;
  previewUrl: string;
  drawable: ImageBitmap | HTMLImageElement;
  htmlImage: HTMLImageElement;
  wasHeic?: boolean;
  dispose: () => void;
}

export const IMAGE_ACCEPT_ATTR =
  'image/*,.heic,.heif,.HEIC,.HEIF,.avif,.webp,.jpg,.jpeg,.png';

export function isSupportedImageFile(file: File): boolean {
  if (file.type && file.type.toLowerCase().startsWith('image/')) {
    return true;
  }
  return /\.(heic|heif|jpe?g|png|webp|bmp|gif|avif)$/i.test(file.name);
}

export async function isHeicFile(file: File): Promise<boolean> {
  const lowerType = (file.type || '').toLowerCase();
  if (lowerType.includes('heic') || lowerType.includes('heif')) {
    return true;
  }
  if (/\.(heic|heif)$/i.test(file.name)) {
    return true;
  }
  // Inspect ISO BMFF ftyp brand in first 16 bytes in case extension was renamed
  if (file.size >= 12) {
    try {
      const header = new Uint8Array(await file.slice(0, 16).arrayBuffer());
      const boxType = String.fromCharCode(header[4], header[5], header[6], header[7]);
      if (boxType === 'ftyp') {
        const brand = String.fromCharCode(
          header[8],
          header[9],
          header[10],
          header[11]
        ).toLowerCase();
        if (['heic', 'heix', 'hevc', 'hevx', 'heim', 'heis', 'mif1', 'msf1'].includes(brand)) {
          return true;
        }
      }
    } catch {
      // Ignore slice errors
    }
  }
  return false;
}

/**
 * Converts a `.heic` / `.heif` file locally into a standard sRGB PNG `File`:
 * 1) Primary: Local Python `pillow-heif` endpoint (`/api/convert-heic`) — fast C decoder with full
 *    Apple Display-P3 ICC -> sRGB color management and EXIF orientation normalization.
 * 2) Fallback: Pure client-side `heic2any` WASM/JS decoder when running in browser-only offline mode.
 */
export async function convertHeicToStandardFile(file: File): Promise<File> {
  const stem = stripExtension(file.name);
  const targetName = `${stem}.png`;

  // 1. Try fast native backend conversion first (/api/convert-heic -> direct 127.0.0.1:8000 fallback)
  const endpoints = ['/api/convert-heic', 'http://127.0.0.1:8000/api/convert-heic'];
  for (const url of endpoints) {
    try {
      const form = new FormData();
      form.append('file', file);
      form.append('output_format', 'png');
      const ctrl = new AbortController();
      const timer = window.setTimeout(() => ctrl.abort(), 30000);
      try {
        const resp = await fetch(url, {
          method: 'POST',
          body: form,
          signal: ctrl.signal,
        });
        if (resp.ok) {
          const blob = await resp.blob();
          if (blob.size > 0) {
            return new File([blob], targetName, {
              type: 'image/png',
              lastModified: file.lastModified,
            });
          }
        }
      } finally {
        window.clearTimeout(timer);
      }
    } catch {
      // Fall through to next endpoint or client-side WASM fallback
    }
  }

  // 2. Pure client-side offline fallback via heic2any
  try {
    const heic2anyMod = await import('heic2any');
    const heic2any = heic2anyMod.default;
    const converted = await heic2any({
      blob: file,
      toType: 'image/png',
    });
    const firstBlob = Array.isArray(converted) ? converted[0] : converted;
    if (!firstBlob || firstBlob.size === 0) {
      throw new Error('HEIC dönüşümü boş çıktı üretti.');
    }
    return new File([firstBlob], targetName, {
      type: 'image/png',
      lastModified: file.lastModified,
    });
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(`HEIC görseli dönüştürülemedi (${file.name}): ${detail}`);
  }
}

function loadHtmlImageFromUrl(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.decoding = 'async';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Görsel okunamadı.'));
    img.src = url;
  });
}

/**
 * Loads an image File (including Apple `.HEIC` / `.HEIF` photos!) respecting EXIF orientation
 * and prepares both an `ImageBitmap` and an `HTMLImageElement`.
 */
export interface LoadImageAssetOptions {
  /**
   * When true, no `ImageBitmap` copy is created (only the `HTMLImageElement` is kept).
   * Saves 20-50 MB of GPU/RAM per photo on low-VRAM machines. Default: false.
   */
  skipBitmap?: boolean;
}

export async function loadImageAsset(
  rawFile: File,
  options?: LoadImageAssetOptions
): Promise<LoadedImageAsset> {
  const skipBitmap = options?.skipBitmap ?? false;
  const wasHeic = await isHeicFile(rawFile);
  const workingFile = wasHeic ? await convertHeicToStandardFile(rawFile) : rawFile;

  const previewUrl = URL.createObjectURL(workingFile);
  try {
    const htmlImage = await loadHtmlImageFromUrl(previewUrl);
    let drawable: ImageBitmap | HTMLImageElement = htmlImage;
    let width = htmlImage.naturalWidth || htmlImage.width;
    let height = htmlImage.naturalHeight || htmlImage.height;

    if (!skipBitmap && typeof createImageBitmap === 'function') {
      try {
        const bitmap = await createImageBitmap(workingFile, {
          imageOrientation: 'from-image',
        });
        drawable = bitmap;
        width = bitmap.width;
        height = bitmap.height;
      } catch {
        // Fallback to HTMLImageElement
      }
    }

    const id = `img_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    let disposed = false;

    return {
      id,
      file: workingFile,
      name: rawFile.name,
      width,
      height,
      previewUrl,
      drawable,
      htmlImage,
      wasHeic,
      dispose: () => {
        if (disposed) return;
        disposed = true;
        URL.revokeObjectURL(previewUrl);
        if (typeof ImageBitmap !== 'undefined' && drawable instanceof ImageBitmap) {
          try {
            drawable.close();
          } catch {
            // ignore
          }
        }
      },
    };
  } catch (err) {
    URL.revokeObjectURL(previewUrl);
    throw err;
  }
}

function releaseCanvas(canvas: HTMLCanvasElement): void {
  canvas.width = 1;
  canvas.height = 1;
}

/**
 * High-quality progressive (0.5x steps) downscale of any drawable into a fresh canvas.
 * Intermediate canvases are released immediately (width = height = 1).
 */
function downscaleToCanvas(
  source: CanvasImageSource,
  srcW: number,
  srcH: number,
  targetW: number,
  targetH: number
): HTMLCanvasElement {
  let curSource: CanvasImageSource = source;
  let curW = srcW;
  let curH = srcH;
  let curCanvas: HTMLCanvasElement | null = null;

  while (true) {
    const nextW = curW * 0.5 > targetW ? Math.ceil(curW * 0.5) : targetW;
    const nextH = curH * 0.5 > targetH ? Math.ceil(curH * 0.5) : targetH;
    const next = document.createElement('canvas');
    next.width = nextW;
    next.height = nextH;
    const ctx = next.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      releaseCanvas(next);
      if (curCanvas) releaseCanvas(curCanvas);
      throw new Error('Canvas bağlamı açılamadı.');
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(curSource, 0, 0, nextW, nextH);
    if (curCanvas) releaseCanvas(curCanvas);
    curCanvas = next;
    curSource = next;
    curW = nextW;
    curH = nextH;
    if (nextW === targetW && nextH === targetH) break;
  }
  return curCanvas as HTMLCanvasElement;
}

function canvasToObjectUrl(
  canvas: HTMLCanvasElement,
  mime: string,
  quality?: number
): Promise<string> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (!blob) {
          reject(new Error('Önizleme oluşturulamadı.'));
          return;
        }
        resolve(URL.createObjectURL(blob));
      },
      mime,
      quality
    );
  });
}

/**
 * Tiny (default max 160px edge) PNG blob URL for queue strips. The temporary canvas is released
 * immediately so no large GPU texture stays alive.
 */
export async function createThumbnailUrl(
  source: CanvasImageSource,
  srcW: number,
  srcH: number,
  maxEdge = 160
): Promise<string> {
  const ratio = Math.min(1, maxEdge / Math.max(srcW, srcH));
  const tw = Math.max(1, Math.round(srcW * ratio));
  const th = Math.max(1, Math.round(srcH * ratio));
  const canvas = downscaleToCanvas(source, srcW, srcH, tw, th);
  try {
    return await canvasToObjectUrl(canvas, 'image/png');
  } finally {
    releaseCanvas(canvas);
  }
}

/**
 * Creates a downscaled (max `maxEdge` px) high-quality PNG blob URL from a (possibly gigantic)
 * image blob so the viewer in "fit" mode never uploads a 25 MP texture to a 2 GB GPU.
 * Prefers `createImageBitmap` with high-quality resize (decode never hits the GPU), then falls
 * back to a 0.5x progressive canvas chain. All temporary canvases are released afterwards.
 */
export async function createFitPreviewUrl(
  blob: Blob,
  width: number,
  height: number,
  maxEdge = 2560
): Promise<string> {
  const ratio = Math.min(1, maxEdge / Math.max(width, height));
  const tw = Math.max(1, Math.round(width * ratio));
  const th = Math.max(1, Math.round(height * ratio));

  if (typeof createImageBitmap === 'function') {
    let bitmap: ImageBitmap | null = null;
    try {
      bitmap = await createImageBitmap(blob, {
        resizeWidth: tw,
        resizeHeight: th,
        resizeQuality: 'high',
      });
      const canvas = document.createElement('canvas');
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(bitmap, 0, 0);
        try {
          return await canvasToObjectUrl(canvas, 'image/png');
        } finally {
          releaseCanvas(canvas);
        }
      }
      releaseCanvas(canvas);
    } catch {
      // fall through to canvas chain
    } finally {
      try {
        bitmap?.close();
      } catch {
        // ignore
      }
    }
  }

  const tmpUrl = URL.createObjectURL(blob);
  try {
    const img = await loadHtmlImageFromUrl(tmpUrl);
    const canvas = downscaleToCanvas(img, img.naturalWidth || width, img.naturalHeight || height, tw, th);
    try {
      return await canvasToObjectUrl(canvas, 'image/png');
    } finally {
      releaseCanvas(canvas);
    }
  } finally {
    URL.revokeObjectURL(tmpUrl);
  }
}

export function stripExtension(filename: string): string {
  return filename.replace(/\.[^/.]+$/, '') || 'gorsel';
}
