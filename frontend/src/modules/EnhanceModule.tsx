import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Upload,
  Sparkles,
  Download,
  ArrowRight,
  ZoomIn,
  Info,
  CheckCircle2,
  ShieldAlert,
  RefreshCcw,
  RotateCcw,
  MoveHorizontal,
  UserCheck,
  X,
  Square,
} from 'lucide-react';
import { ExportFormat, ModuleId, TransferredAsset } from '../types/studio';
import {
  IMAGE_ACCEPT_ATTR,
  LoadedImageAsset,
  createFitPreviewUrl,
  createThumbnailUrl,
  isSupportedImageFile,
  loadImageAsset,
  stripExtension,
} from '../utils/imageLoader';
import { triggerBlobDownload } from '../utils/canvasExport';
import { enhanceImageInBrowserFallback } from '../utils/browserEnhanceFallback';
import JSZip from 'jszip';

type EnhanceMode = 'natural' | 'portrait' | 'detail';
type ZoomMode = 'fit' | '100' | '200';

interface EnhancePresetConfig {
  id: EnhanceMode;
  label: string;
  desc: string;
  naturalness: number;
  sharpen: number;
  denoise: number;
  faceProtect: boolean;
}

const ENHANCE_PRESETS: EnhancePresetConfig[] = [
  {
    id: 'natural',
    label: 'Doğal Dokunuş',
    desc: 'Real-ESRGAN netliği + doğal fotoğraf dokusu',
    naturalness: 52,
    sharpen: 45,
    denoise: 25,
    faceProtect: true,
  },
  {
    id: 'portrait',
    label: 'Portre & Yüz Koruma',
    desc: 'Göz ve saçları netleştirir, cilt dokusunu doğal korur',
    naturalness: 68,
    sharpen: 36,
    denoise: 30,
    faceProtect: true,
  },
  {
    id: 'detail',
    label: 'Netlik & Detay',
    desc: 'Manzara, mekan ve ürün çekimleri için maksimum Real-ESRGAN netliği',
    naturalness: 25,
    sharpen: 72,
    denoise: 20,
    faceProtect: false,
  },
];

/** Outputs above this many pixels get a downscaled preview for "Sığdır" mode (GPU memory guard). */
const LARGE_OUTPUT_PIXELS = 3_600_000;
const FIT_PREVIEW_MAX_EDGE = 2560;
/** Source images above this many pixels also get a downscaled "fit" preview. */
const LARGE_SOURCE_PIXELS = 6_000_000;
/**
 * No hard timeout: the user explicitly wants slow PCs to simply wait until the AI finishes (they can always
 * press "İptal"). Kept as a very large safety net only (6 hours).
 */
const ENHANCE_HARD_TIMEOUT_MS = 6 * 60 * 60 * 1000;
/** How many times a server-side failure (e.g. 503 low memory) is retried with a visible waiting message. */
const ENHANCE_SERVER_RETRIES = 6;

interface EnhancedResultState {
  blob: Blob;
  /** Full-resolution blob URL (used for %100 / %200 zoom). */
  url: string;
  /** Downscaled (max 2560px) blob URL for "Sığdır" mode; equals `url` for small outputs. */
  previewFitUrl: string;
  width: number;
  height: number;
  engineUsed: string;
  facesProtected: number;
  processMs: number;
  usedFallback: boolean;
  format: ExportFormat;
  /** Mini-AI post-check: non-empty when the result may look artificial / over-sharpened. */
  qualityNote: string;
}

/** Result of the "Otomatik Ayar" mini-AI analysis (POST /api/analyze). */
interface AutoAnalysis {
  features: Record<string, number>;
  suggested: { naturalness: number; sharpen: number; denoise: number; mode: EnhanceMode };
  settings: {
    mode: EnhanceMode;
    naturalness: number;
    sharpen: number;
    denoise: number;
    face_protect: boolean;
    scale: number;
  };
  learned_from: number;
  summary: string;
}

type EnhanceQueueStatus = 'pending' | 'processing' | 'ready' | 'error';

/** Enhance settings are stored PER PHOTO, so editing one photo never changes the others. */
interface EnhanceSettings {
  scale: 1 | 2 | 4;
  mode: EnhanceMode;
  naturalness: number;
  sharpen: number;
  denoise: number;
  faceProtect: boolean;
}

const DEFAULT_SETTINGS: EnhanceSettings = {
  scale: 2,
  mode: 'natural',
  naturalness: 52,
  sharpen: 45,
  denoise: 25,
  faceProtect: true,
};

interface EnhanceQueueItem {
  id: string;
  settings: EnhanceSettings;
  asset: LoadedImageAsset;
  status: EnhanceQueueStatus;
  result: EnhancedResultState | null;
  errorMsg: string | null;
  progressPct: number;
  stageLabel: string;
  /** Tiny (<=160px) thumbnail for the queue strip. */
  thumbUrl: string;
  /** Downscaled "fit" preview of the source for very large photos (null = use previewUrl). */
  srcFitUrl: string | null;
}

type EnhanceOutcome = 'ready' | 'error' | 'canceled';
type CancelReason = 'user' | 'remove' | 'timeout';

interface EnhanceJobHandle {
  controller: AbortController;
  jobId: string;
  cancelReason: CancelReason | null;
}

function newJobId(): string {
  return `enh_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
}

function revokeResultUrls(res: EnhancedResultState | null | undefined): void {
  if (!res) return;
  URL.revokeObjectURL(res.url);
  if (res.previewFitUrl && res.previewFitUrl !== res.url) {
    URL.revokeObjectURL(res.previewFitUrl);
  }
}

function revokeItemUrls(it: EnhanceQueueItem): void {
  it.asset.dispose();
  revokeResultUrls(it.result);
  if (it.thumbUrl && it.thumbUrl !== it.asset.previewUrl) {
    URL.revokeObjectURL(it.thumbUrl);
  }
  if (it.srcFitUrl) URL.revokeObjectURL(it.srcFitUrl);
}

function sendBackendCancel(jobId: string): void {
  void fetch(`/api/enhance-cancel?job_id=${encodeURIComponent(jobId)}`, {
    method: 'POST',
  }).catch(() => undefined);
}

async function probeBackendOnline(): Promise<boolean> {
  const ctrl = new AbortController();
  const timer = window.setTimeout(() => ctrl.abort(), 2000);
  try {
    const res = await fetch('/api/health', { signal: ctrl.signal, cache: 'no-store' });
    return res.ok;
  } catch {
    return false;
  } finally {
    window.clearTimeout(timer);
  }
}

async function readErrorDetail(response: Response): Promise<string> {
  try {
    const text = await response.text();
    if (!text) return '';
    try {
      const json = JSON.parse(text) as { detail?: unknown; error?: unknown; message?: unknown };
      const d = json.detail ?? json.error ?? json.message;
      if (typeof d === 'string') return d.slice(0, 240);
      if (d) return JSON.stringify(d).slice(0, 240);
    } catch {
      // not JSON
    }
    return text.slice(0, 240);
  } catch {
    return '';
  }
}

function waitMs(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve();
      return;
    }
    const timer = window.setTimeout(resolve, ms);
    signal.addEventListener(
      'abort',
      () => {
        window.clearTimeout(timer);
        resolve();
      },
      { once: true }
    );
  });
}

interface EnhanceModuleProps {
  incomingAsset: TransferredAsset | null;
  onConsumeIncoming: () => void;
  onTransferToModule: (target: ModuleId, fileOrFiles: File | File[]) => void;
  onRefreshHealth: () => void;
}

export const EnhanceModule: React.FC<EnhanceModuleProps> = ({
  incomingAsset,
  onConsumeIncoming,
  onTransferToModule,
  onRefreshHealth,
}) => {
  const [items, setItems] = useState<EnhanceQueueItem[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [batchInfo, setBatchInfo] = useState<{ idx: number; total: number } | null>(null);

  const activeItem = items.find((it) => it.id === activeId) ?? null;
  const sourceAsset = activeItem?.asset ?? null;
  const result = activeItem?.result ?? null;
  const processingItem = items.find((it) => it.status === 'processing') ?? null;
  const anyProcessing = processingItem !== null;
  const isActiveProcessing = activeItem?.status === 'processing';
  const isBatchProcessing = batchInfo !== null;

  // `defaults` is used for newly added photos (and shown when the queue is empty)
  const [defaults, setDefaults] = useState<EnhanceSettings>(DEFAULT_SETTINGS);
  const defaultsRef = useRef<EnhanceSettings>(defaults);
  defaultsRef.current = defaults;
  const [applyToAll, setApplyToAll] = useState<boolean>(false);
  const settings = activeItem?.settings ?? defaults;
  const { scale, mode, naturalness, sharpen, denoise, faceProtect } = settings;

  // Change settings of the selected photo, or of every photo when "Tüm fotoğraflara uygula" is on
  const updateSettings = (patch: Partial<EnhanceSettings>) => {
    if (applyToAll || !activeItem) setDefaults((d) => ({ ...d, ...patch }));
    const targetId = activeItem?.id;
    setItems((prev) =>
      prev.map((it) =>
        applyToAll || it.id === targetId ? { ...it, settings: { ...it.settings, ...patch } } : it
      )
    );
  };
  const setScale = (v: 1 | 2 | 4) => updateSettings({ scale: v });
  const setNaturalness = (v: number) => updateSettings({ naturalness: v });
  const setSharpen = (v: number) => updateSettings({ sharpen: v });
  const setDenoise = (v: number) => updateSettings({ denoise: v });
  const setFaceProtect = (v: boolean) => updateSettings({ faceProtect: v });

  // Turning the toggle on copies the selected photo's settings to all photos right away
  const toggleApplyToAll = () => {
    const next = !applyToAll;
    setApplyToAll(next);
    if (next && activeItem) {
      const copy = activeItem.settings;
      setDefaults(copy);
      setItems((prev) => prev.map((it) => ({ ...it, settings: { ...copy } })));
    }
  };
  const [outputFormat, setOutputFormat] = useState<ExportFormat>('png');
  const [jpegQuality, setJpegQuality] = useState<number>(92);

  const [loadError, setLoadError] = useState<string | null>(null);

  const [splitPct, setSplitPct] = useState<number>(50);
  const [zoomMode, setZoomMode] = useState<ZoomMode>('fit');
  const [isDraggingOver, setIsDraggingOver] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const compareContainerRef = useRef<HTMLDivElement | null>(null);
  const isDraggingSplitRef = useRef<boolean>(false);

  const itemsRef = useRef<EnhanceQueueItem[]>([]);
  itemsRef.current = items;
  const jobsRef = useRef<Map<string, EnhanceJobHandle>>(new Map());
  const batchRunningRef = useRef<boolean>(false);
  const batchCancelRef = useRef<boolean>(false);

  useEffect(() => {
    const jobs = jobsRef.current;
    return () => {
      for (const handle of jobs.values()) {
        handle.cancelReason = 'remove';
        handle.controller.abort();
        sendBackendCancel(handle.jobId);
      }
      for (const it of itemsRef.current) {
        revokeItemUrls(it);
      }
    };
  }, []);

  const patchItem = useCallback((itemId: string, patch: Partial<EnhanceQueueItem>) => {
    setItems((prev) => prev.map((it) => (it.id === itemId ? { ...it, ...patch } : it)));
  }, []);

  const loadNewSourceFiles = useCallback(async (files: File[]) => {
    if (files.length === 0) return;
    setLoadError(null);
    const loaded: EnhanceQueueItem[] = [];
    for (const file of files) {
      try {
        // No ImageBitmap copy: saves 20-50 MB of GPU/RAM per photo on low-VRAM laptops.
        const asset = await loadImageAsset(file, { skipBitmap: true });
        let thumbUrl = asset.previewUrl; // fallback (revoking a URL twice is a harmless no-op)
        try {
          thumbUrl = await createThumbnailUrl(asset.htmlImage, asset.width, asset.height, 160);
        } catch {
          // keep fallback
        }
        let srcFitUrl: string | null = null;
        if (asset.width * asset.height > LARGE_SOURCE_PIXELS) {
          try {
            srcFitUrl = await createThumbnailUrl(
              asset.htmlImage,
              asset.width,
              asset.height,
              FIT_PREVIEW_MAX_EDGE
            );
          } catch {
            srcFitUrl = null;
          }
        }
        loaded.push({
          id: `enh_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          settings: { ...defaultsRef.current },
          asset,
          status: 'pending',
          result: null,
          errorMsg: null,
          progressPct: 0,
          stageLabel: '',
          thumbUrl,
          srcFitUrl,
        });
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : 'Görsel yüklenemedi.');
      }
    }
    if (loaded.length === 0) return;
    setItems((prev) => [...prev, ...loaded]);
    setActiveId(loaded[0].id);
    setSplitPct(50);
    setZoomMode('fit');
  }, []);

  useEffect(() => {
    if (!incomingAsset) return;
    const files = incomingAsset.files?.length ? incomingAsset.files : [incomingAsset.file];
    onConsumeIncoming();
    void loadNewSourceFiles(files);
  }, [incomingAsset, onConsumeIncoming, loadNewSourceFiles]);

  // ---- "Otomatik Ayar" mini-AI: analyse the active photo and set the sliders; learns from final choices ----
  const autoAnalysisRef = useRef<Map<string, AutoAnalysis>>(new Map());
  const [autoBusy, setAutoBusy] = useState<boolean>(false);
  const [autoSummaries, setAutoSummaries] = useState<Record<string, string>>({});
  const autoSummary = activeItem ? autoSummaries[activeItem.id] ?? '' : '';

  const handleAutoTune = async () => {
    if (!activeItem || autoBusy) return;
    // With "apply to all" on, each photo is analysed separately and gets ITS OWN suggestion
    const targets = applyToAll ? itemsRef.current.slice() : [activeItem];
    const note = (id: string, text: string) => setAutoSummaries((m) => ({ ...m, [id]: text }));
    setAutoBusy(true);
    try {
      for (const target of targets) {
        note(target.id, 'Fotoğraf analiz ediliyor…');
        try {
          const fd = new FormData();
          fd.append('file', target.asset.file);
          const r = await fetch('/api/analyze', { method: 'POST', body: fd });
          if (!r.ok) throw new Error(`HTTP ${r.status}`);
          const a = (await r.json()) as AutoAnalysis;
          autoAnalysisRef.current.set(target.id, a);
          setItems((prev) =>
            prev.map((it) =>
              it.id === target.id
                ? {
                    ...it,
                    settings: {
                      ...it.settings,
                      mode: a.settings.mode,
                      naturalness: Math.round(a.settings.naturalness * 100),
                      sharpen: Math.round(a.settings.sharpen * 100),
                      denoise: Math.round(a.settings.denoise * 100),
                      faceProtect: a.settings.face_protect,
                    },
                  }
                : it
            )
          );
          const scaleHint =
            a.settings.scale !== target.settings.scale ? ` Önerilen ölçek: ${a.settings.scale}x.` : '';
          note(target.id, `Otomatik ayarlandı: ${a.summary}.${scaleHint}`);
        } catch {
          note(target.id, 'Analiz yapılamadı (yapay zekâ servisi yanıt vermedi). Ayarlar değiştirilmedi.');
        }
      }
    } finally {
      setAutoBusy(false);
    }
  };

  const applyPreset = (preset: EnhancePresetConfig) => {
    updateSettings({
      mode: preset.id,
      naturalness: preset.naturalness,
      sharpen: preset.sharpen,
      denoise: preset.denoise,
      faceProtect: preset.faceProtect,
    });
  };

  const cancelItemJob = useCallback((itemId: string, reason: CancelReason) => {
    const handle = jobsRef.current.get(itemId);
    if (!handle) return;
    if (!handle.cancelReason) handle.cancelReason = reason;
    handle.controller.abort();
    sendBackendCancel(handle.jobId);
  }, []);

  const handleCancelQueue = () => {
    batchCancelRef.current = true;
    for (const id of Array.from(jobsRef.current.keys())) {
      cancelItemJob(id, 'user');
    }
  };

  const removeItem = (itemId: string) => {
    const it = itemsRef.current.find((x) => x.id === itemId);
    if (!it) return;
    cancelItemJob(itemId, 'remove');
    const list = itemsRef.current;
    const idx = list.findIndex((x) => x.id === itemId);
    const neighbour = list[idx + 1] ?? list[idx - 1] ?? null;
    setActiveId((cur) => (cur === itemId ? neighbour?.id ?? null : cur));
    setItems((prev) => prev.filter((x) => x.id !== itemId));
    revokeItemUrls(it);
  };

  const runEnhanceForItem = useCallback(
    async (itemId: string): Promise<EnhanceOutcome> => {
      const target = itemsRef.current.find((it) => it.id === itemId);
      if (!target || jobsRef.current.has(itemId)) return 'canceled';
      const { scale, mode, naturalness, sharpen, denoise, faceProtect } = target.settings;

      const controller = new AbortController();
      const handle: EnhanceJobHandle = { controller, jobId: newJobId(), cancelReason: null };
      jobsRef.current.set(itemId, handle);

      patchItem(itemId, {
        status: 'processing',
        errorMsg: null,
        progressPct: 4,
        stageLabel: 'Hazırlanıyor',
      });

      let lastPct = 4;
      let softPct = 4;
      let polling = false;
      let stopped = false;

      const pushProgress = (pct: number, stage?: string) => {
        lastPct = Math.max(lastPct, pct);
        patchItem(itemId, {
          progressPct: Math.round(lastPct * 10) / 10,
          ...(stage ? { stageLabel: stage } : {}),
        });
      };

      const pollTimer = window.setInterval(async () => {
        if (polling || stopped) return;
        polling = true;
        try {
          let handled = false;
          try {
            const resp = await fetch(
              `/api/enhance-progress?job_id=${encodeURIComponent(handle.jobId)}`,
              { cache: 'no-store' }
            );
            if (resp.ok) {
              const data = (await resp.json()) as { status?: string; pct?: number; stage?: string };
              if (!stopped && (data.status === 'queued' || data.status === 'running')) {
                const pct = Math.max(1, Math.min(99, Number(data.pct) || 0));
                softPct = Math.max(softPct, pct);
                pushProgress(pct, data.stage || undefined);
                handled = true;
              } else if (!stopped && data.status === 'done') {
                pushProgress(95, data.stage || 'Sonuç indiriliyor');
                handled = true;
              }
            }
          } catch {
            // ignore: soft progress below
          }
          if (!handled && !stopped) {
            softPct = Math.min(90, softPct + (90 - softPct) * 0.06);
            pushProgress(softPct, lastPct < 15 ? 'Yapay zekâ motoru çalışıyor' : undefined);
          }
        } finally {
          polling = false;
        }
      }, 700);

      const hardTimeout = window.setTimeout(() => {
        if (!handle.cancelReason) handle.cancelReason = 'timeout';
        controller.abort();
        sendBackendCancel(handle.jobId);
      }, ENHANCE_HARD_TIMEOUT_MS);

      const commitResult = async (
        blob: Blob,
        outW: number,
        outH: number,
        meta: {
          engineUsed: string;
          facesProtected: number;
          processMs: number;
          usedFallback: boolean;
          qualityNote: string;
        }
      ): Promise<boolean> => {
        const url = URL.createObjectURL(blob);
        let previewFitUrl = url;
        if (outW * outH > LARGE_OUTPUT_PIXELS) {
          pushProgress(95, 'Önizleme hazırlanıyor');
          try {
            previewFitUrl = await createFitPreviewUrl(blob, outW, outH, FIT_PREVIEW_MAX_EDGE);
          } catch {
            previewFitUrl = url;
          }
        }
        const res: EnhancedResultState = {
          blob,
          url,
          previewFitUrl,
          width: outW,
          height: outH,
          engineUsed: meta.engineUsed,
          facesProtected: meta.facesProtected,
          processMs: meta.processMs,
          usedFallback: meta.usedFallback,
          format: outputFormat,
          qualityNote: meta.qualityNote,
        };
        const existing = itemsRef.current.find((it) => it.id === itemId);
        if (!existing) {
          revokeResultUrls(res);
          return false;
        }
        const oldResult = existing.result;
        setItems((prev) =>
          prev.map((it) =>
            it.id === itemId
              ? {
                  ...it,
                  status: 'ready',
                  result: res,
                  errorMsg: null,
                  progressPct: 100,
                  stageLabel: meta.usedFallback ? 'Yedek motor tamamlandı' : 'Tamamlandı',
                }
              : it
          )
        );
        revokeResultUrls(oldResult);
        return true;
      };

      const buildForm = (): FormData => {
        const fd = new FormData();
        fd.append('file', target.asset.file);
        fd.append('scale', String(scale));
        fd.append('mode', mode);
        fd.append('denoise', (denoise / 100).toFixed(2));
        fd.append('sharpen', (sharpen / 100).toFixed(2));
        fd.append('naturalness', (naturalness / 100).toFixed(2));
        fd.append('face_protect', String(faceProtect));
        fd.append('output_format', outputFormat);
        fd.append('jpeg_quality', String(jpegQuality));
        fd.append('job_id', handle.jobId);
        return fd;
      };

      const markError = (msg: string): EnhanceOutcome => {
        patchItem(itemId, {
          status: 'error',
          errorMsg: msg,
          progressPct: 0,
          stageLabel: '',
        });
        return 'error';
      };

      const markCanceled = (): EnhanceOutcome => {
        setItems((prev) =>
          prev.map((it) =>
            it.id === itemId
              ? {
                  ...it,
                  status: it.result ? 'ready' : 'pending',
                  errorMsg: null,
                  progressPct: 0,
                  stageLabel: '',
                }
              : it
          )
        );
        return 'canceled';
      };

      try {
        const t0 = performance.now();
        let response: Response | null = null;
        let failure: { status: number; detail: string } | null = null;
        let backendOnline = true;

        let serverFailures = 0;
        for (let attempt = 0; ; attempt++) {
          try {
            handle.jobId = newJobId();
            const r = await fetch('/api/enhance', {
              method: 'POST',
              body: buildForm(),
              signal: controller.signal,
            });
            if (r.ok) {
              response = r;
              break;
            }
            if (r.status === 499) {
              if (!handle.cancelReason) handle.cancelReason = 'user';
              break;
            }
            failure = { status: r.status, detail: await readErrorDetail(r) };
          } catch (err) {
            if (controller.signal.aborted) break;
            failure = { status: 0, detail: err instanceof Error ? err.message : '' };
          }
          if (controller.signal.aborted || handle.cancelReason) break;

          backendOnline = await probeBackendOnline();
          if (!backendOnline) {
            // AI service restarting / busy: WAIT for it (never fake a result with a browser upscale).
            patchItem(itemId, {
              stageLabel: 'Yapay zekâ servisi yanıt vermiyor, yeniden bağlanılıyor… (bekleniyor, iptal edebilirsiniz)',
            });
            await waitMs(4000, controller.signal);
            if (controller.signal.aborted) break;
            continue;
          }
          serverFailures += 1;
          if (serverFailures > ENHANCE_SERVER_RETRIES) break;
          lastPct = 4;
          softPct = 4;
          const waitSec = Math.min(60, 10 * serverFailures);
          patchItem(itemId, {
            progressPct: 4,
            stageLabel:
              failure && failure.status === 503
                ? `Bellek yetersiz, ${waitSec} sn sonra yeniden denenecek (${serverFailures}/${ENHANCE_SERVER_RETRIES})`
                : `Sunucu hata verdi, ${waitSec} sn sonra yeniden denenecek (${serverFailures}/${ENHANCE_SERVER_RETRIES})`,
          });
          await waitMs(waitSec * 1000, controller.signal);
          if (controller.signal.aborted) break;
        }

        if (handle.cancelReason === 'timeout') {
          return markError(
            'İşlem çok uzun sürdü ve durduruldu. Daha düşük ölçek (2x) veya daha küçük fotoğraf deneyin.'
          );
        }
        if (handle.cancelReason || controller.signal.aborted) {
          return markCanceled();
        }

        if (response) {
          pushProgress(92, 'Sonuç alınıyor');
          const blob = await response.blob();
          let outW = Number(response.headers.get('X-Output-Width') || 0);
          let outH = Number(response.headers.get('X-Output-Height') || 0);
          if (!outW || !outH) {
            const tmpUrl = URL.createObjectURL(blob);
            try {
              const tempImg = await new Promise<HTMLImageElement>((resolve, reject) => {
                const im = new Image();
                im.onload = () => resolve(im);
                im.onerror = () => reject(new Error('Çıktı görseli okunamadı.'));
                im.src = tmpUrl;
              });
              outW = tempImg.naturalWidth;
              outH = tempImg.naturalHeight;
              tempImg.src = '';
            } finally {
              URL.revokeObjectURL(tmpUrl);
            }
          }
          const processMs =
            Number(response.headers.get('X-Process-Ms') || 0) ||
            Math.round(performance.now() - t0);
          const ok = await commitResult(blob, outW, outH, {
            engineUsed: response.headers.get('X-Engine-Used') || 'Yerel Python Hibrit AI Motoru',
            facesProtected: Number(response.headers.get('X-Faces-Protected') || 0),
            processMs,
            usedFallback: false,
            qualityNote: decodeURIComponent(response.headers.get('X-Quality-Note') || ''),
          });
          // Mini-AI learning: remember what the user finally chose for this kind of photo.
          const analysis = autoAnalysisRef.current.get(itemId);
          if (ok && analysis) {
            void fetch('/api/analyze-feedback', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                features: analysis.features,
                suggested: analysis.suggested,
                chosen: { naturalness: naturalness / 100, sharpen: sharpen / 100, denoise: denoise / 100 },
              }),
            }).catch(() => undefined);
          }
          onRefreshHealth();
          return ok ? 'ready' : 'canceled';
        }

        if (backendOnline && failure) {
          // Python service is UP but failed: NEVER pass off a plain browser upscale as "AI done".
          const hint = scale === 4 ? ' 4x çok yüksek bellek kullanır; 2x ile deneyin.' : '';
          const code = failure.status ? ` (HTTP ${failure.status})` : '';
          const detail = failure.detail ? ` Ayrıntı: ${failure.detail}` : '';
          return markError(
            `Python AI servisi çalışıyor ancak bu fotoğrafı işleyemedi${code}.${hint}${detail} "Tekrar Dene" ile yeniden başlatabilirsiniz.`
          );
        }

        // Python service is truly offline -> clearly-labelled browser fallback engine.
        pushProgress(Math.max(lastPct, 10), 'Python servisi kapalı — tarayıcı yedek motoru çalışıyor');
        stopped = true; // stop polling/soft creep: fallback reports real progress
        window.clearInterval(pollTimer);
        const fb = await enhanceImageInBrowserFallback({
          file: target.asset.file,
          scale,
          mode,
          denoise: denoise / 100,
          sharpen: sharpen / 100,
          naturalness: naturalness / 100,
          faceProtect,
          outputFormat,
          jpegQuality,
          signal: controller.signal,
          onProgress: (p) => pushProgress(p),
        });
        const ok = await commitResult(fb.blob, fb.width, fb.height, {
          engineUsed: fb.engineUsed,
          facesProtected: 0,
          processMs: fb.processMs,
          usedFallback: true,
          qualityNote: '',
        });
        onRefreshHealth();
        return ok ? 'ready' : 'canceled';
      } catch (err) {
        if (controller.signal.aborted || (err instanceof DOMException && err.name === 'AbortError')) {
          return handle.cancelReason === 'timeout'
            ? markError('İşlem çok uzun sürdü ve durduruldu.')
            : markCanceled();
        }
        return markError(
          err instanceof Error && err.message
            ? err.message
            : 'Kalite artırma işlemi tamamlanamadı.'
        );
      } finally {
        stopped = true;
        window.clearInterval(pollTimer);
        window.clearTimeout(hardTimeout);
        if (jobsRef.current.get(itemId) === handle) jobsRef.current.delete(itemId);
      }
    },
    [
      outputFormat,
      jpegQuality,
      onRefreshHealth,
      patchItem,
    ]
  );

  const handleRunEnhance = async () => {
    if (!activeItem || jobsRef.current.size > 0 || batchRunningRef.current) return;
    await runEnhanceForItem(activeItem.id);
  };

  const handleRunAllEnhance = async () => {
    if (batchRunningRef.current || jobsRef.current.size > 0 || items.length === 0) return;
    const pendingItems = itemsRef.current.filter((it) => it.status !== 'ready');
    let targets = pendingItems.length > 0 ? pendingItems : itemsRef.current.slice();
    // Process the photo the user is looking at first; only switch activeId if the current
    // photo is NOT already ready (never yank the user away from a finished photo!).
    const currentActive = itemsRef.current.find((it) => it.id === activeId) ?? null;
    const activeFirst = targets.find((it) => it.id === activeId);
    if (activeFirst) {
      targets = [activeFirst, ...targets.filter((it) => it.id !== activeFirst.id)];
    } else if (targets.length > 0 && currentActive?.status !== 'ready') {
      setActiveId(targets[0].id);
    }

    batchRunningRef.current = true;
    batchCancelRef.current = false;
    try {
      for (let idx = 0; idx < targets.length; idx++) {
        if (batchCancelRef.current) break;
        const t = targets[idx];
        if (!itemsRef.current.some((it) => it.id === t.id)) continue;
        setBatchInfo({ idx: idx + 1, total: targets.length });
        // NOTE: activeId is deliberately NOT changed here so the user can inspect finished photos.
        await runEnhanceForItem(t.id);
      }
    } finally {
      batchRunningRef.current = false;
      setBatchInfo(null);
    }
  };

  // Keyboard ergonomics: arrow keys nudge the before/after split line, R resets to the default preset
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || target?.isContentEditable) return;

      if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && result) {
        e.preventDefault();
        const step = e.shiftKey ? 10 : 2;
        const delta = e.key === 'ArrowLeft' ? -step : step;
        setSplitPct((prev) => Math.max(0, Math.min(100, prev + delta)));
      } else if ((e.key === 'r' || e.key === 'R') && sourceAsset) {
        e.preventDefault();
        applyPreset(ENHANCE_PRESETS[0]);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  });

  const updateSplitFromClientX = (clientX: number) => {
    const el = compareContainerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setSplitPct(Math.max(0, Math.min(100, pct)));
  };

  const handleDownloadResult = () => {
    if (!result || !sourceAsset) return;
    const ext = result.format === 'jpeg' ? 'jpg' : 'png';
    const base = stripExtension(sourceAsset.name);
    triggerBlobDownload(
      result.blob,
      `${base}_iyilestirilmis_${result.width}x${result.height}.${ext}`
    );
  };

  const handleTransferResult = (targetModule: ModuleId) => {
    if (!sourceAsset) return;
    if (result) {
      const ext = result.format === 'jpeg' ? 'jpg' : 'png';
      const base = stripExtension(sourceAsset.name);
      const file = new File(
        [result.blob],
        `${base}_ai_${result.width}x${result.height}.${ext}`,
        { type: result.blob.type }
      );
      onTransferToModule(targetModule, file);
    } else {
      onTransferToModule(targetModule, sourceAsset.file);
    }
  };

  const readyItems = items.filter((it) => it.result);

  const handleDownloadAllSeparately = () => {
    for (const it of readyItems) {
      const res = it.result;
      if (!res) continue;
      const ext = res.format === 'jpeg' ? 'jpg' : 'png';
      const base = stripExtension(it.asset.name);
      triggerBlobDownload(res.blob, `${base}_iyilestirilmis_${res.width}x${res.height}.${ext}`);
    }
  };

  const handleDownloadAllZip = async () => {
    if (readyItems.length === 0) return;
    const zip = new JSZip();
    for (const it of readyItems) {
      const res = it.result;
      if (!res) continue;
      const ext = res.format === 'jpeg' ? 'jpg' : 'png';
      const base = stripExtension(it.asset.name);
      zip.file(`${base}_iyilestirilmis_${res.width}x${res.height}.${ext}`, res.blob);
    }
    const zipBlob = await zip.generateAsync({ type: 'blob' });
    triggerBlobDownload(zipBlob, `kalite_artirilmis_fotograflar_${readyItems.length}.zip`);
  };

  const handleTransferAllToPost = () => {
    if (items.length === 0) return;
    const files = items.map((it) => {
      const res = it.result;
      if (!res) return it.asset.file;
      const ext = res.format === 'jpeg' ? 'jpg' : 'png';
      const base = stripExtension(it.asset.name);
      return new File([res.blob], `${base}_ai_${res.width}x${res.height}.${ext}`, {
        type: res.blob.type,
      });
    });
    onTransferToModule('post', files);
  };

  const displayTargetW = result ? result.width : sourceAsset ? sourceAsset.width * scale : 0;
  const displayTargetH = result ? result.height : sourceAsset ? sourceAsset.height * scale : 0;

  return (
    <div
      className="h-full w-full flex flex-col lg:flex-row overflow-hidden"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDraggingOver(true);
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingOver(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDraggingOver(false);
        const files = Array.from(e.dataTransfer.files ?? []).filter(isSupportedImageFile);
        if (files.length > 0) void loadNewSourceFiles(files);
      }}
    >
      {/* Left/Center Comparison Stage */}
      <div className="flex-1 min-w-0 min-h-[320px] lg:min-h-0 flex flex-col bg-zinc-950">
        {/* Top Stage Bar */}
        <div className="h-11 px-4 border-b border-zinc-800/80 flex items-center justify-between gap-2 text-xs bg-zinc-900/40 shrink-0">
          <div className="flex items-center gap-2 min-w-0 overflow-hidden">
            {sourceAsset ? (
              <>
                <span className="text-zinc-400">Girdi:</span>
                <span className="font-mono text-zinc-200">
                  {sourceAsset.width}×{sourceAsset.height}px
                </span>
                <span className="text-zinc-600">→</span>
                <span className="text-zinc-400">Hedef:</span>
                <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 font-mono text-[11px]">
                  {displayTargetW}×{displayTargetH}px ({scale}x)
                </span>
                {result && (
                  <span className="hidden md:inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/25 text-[11px] truncate">
                    <CheckCircle2 className="w-3 h-3 shrink-0" />
                    {result.engineUsed} ({result.processMs} ms)
                  </span>
                )}
                {result && result.qualityNote && (
                  <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/10 text-amber-300 border border-amber-500/25 text-[11px]">
                    {result.qualityNote}
                  </span>
                )}
              </>
            ) : (
              <span className="text-zinc-400">
                Doğal Doku Koruyucu Yapay Zekâ Kalite Artırma & Süper Çözünürlük
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {sourceAsset && (
              <div className="flex items-center bg-zinc-900 border border-zinc-800 rounded-lg p-0.5 text-[11px]">
                {(
                  [
                    { id: 'fit', label: 'Sığdır' },
                    { id: '100', label: '%100' },
                    { id: '200', label: '%200' },
                  ] as { id: ZoomMode; label: string }[]
                ).map((z) => (
                  <button
                    key={z.id}
                    type="button"
                    onClick={() => setZoomMode(z.id)}
                    className={`px-2 py-0.5 rounded-md font-medium transition ${
                      zoomMode === z.id
                        ? 'bg-indigo-600 text-white'
                        : 'text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {z.label}
                  </button>
                ))}
              </div>
            )}

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-100 border border-zinc-700 text-[11px] font-medium transition"
            >
              <Upload className="w-3.5 h-3.5" />
              {sourceAsset ? 'Fotoğraf Ekle' : 'Fotoğraf Yükle'}
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept={IMAGE_ACCEPT_ATTR}
              multiple
              className="hidden"
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                e.target.value = '';
                if (files.length > 0) void loadNewSourceFiles(files);
              }}
            />
          </div>
        </div>

        {/* Background Queue Status Bar (never covers the stage) */}
        {processingItem && (
          <div className="px-4 py-1.5 bg-indigo-500/10 border-b border-indigo-500/25 flex items-center gap-3 text-xs text-indigo-100 shrink-0">
            <RefreshCcw className="w-3.5 h-3.5 text-indigo-300 animate-spin shrink-0" />
            <span className="truncate min-w-0 flex-1">
              {batchInfo ? `Kuyruk işleniyor: ${batchInfo.idx}/${batchInfo.total}` : 'İşleniyor'}
              {' — '}
              {processingItem.stageLabel || 'Hazırlanıyor'} (%{Math.round(processingItem.progressPct)})
              <span className="text-indigo-300/70"> · {processingItem.asset.name}</span>
              {!isActiveProcessing && activeItem?.result && (
                <span className="text-emerald-300"> · Seçili fotoğraf hazır, inceleyip indirebilirsiniz</span>
              )}
            </span>
            <div className="hidden sm:block w-28 h-1.5 rounded-full bg-zinc-800 overflow-hidden shrink-0">
              <div
                style={{ width: `${processingItem.progressPct}%` }}
                className="h-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-all duration-300"
              />
            </div>
            <button
              type="button"
              onClick={handleCancelQueue}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-rose-600/80 hover:bg-rose-500 text-white text-[11px] font-semibold shrink-0 transition"
            >
              <Square className="w-3 h-3" />
              Durdur (İptal)
            </button>
          </div>
        )}

        {/* Batch Queue Strip */}
        {items.length > 1 && (
          <div className="h-[72px] px-3 border-b border-zinc-800/80 bg-zinc-900/60 flex items-center gap-2 overflow-x-auto shrink-0">
            {items.map((it, idx) => {
              const active = it.id === activeId;
              const statusLabel =
                it.status === 'ready'
                  ? it.result?.usedFallback
                    ? 'Yedek ✓'
                    : 'Hazır ✓'
                  : it.status === 'processing'
                  ? `%${Math.round(it.progressPct)}`
                  : it.status === 'error'
                  ? 'Hata'
                  : 'Bekliyor';
              const statusClass =
                it.status === 'ready'
                  ? it.result?.usedFallback
                    ? 'bg-amber-500/90 text-white'
                    : 'bg-emerald-500/80 text-white'
                  : it.status === 'processing'
                  ? 'bg-indigo-500/80 text-white'
                  : it.status === 'error'
                  ? 'bg-rose-500/80 text-white'
                  : 'bg-zinc-800/90 text-zinc-300';
              return (
                <div key={it.id} className="relative shrink-0 w-14 h-14">
                  <button
                    type="button"
                    onClick={() => setActiveId(it.id)}
                    title={`${idx + 1}. ${it.asset.name}`}
                    className={`relative w-full h-full rounded-lg overflow-hidden border-2 transition ${
                      active
                        ? 'border-indigo-500 ring-2 ring-indigo-500/40'
                        : 'border-zinc-800 hover:border-zinc-600'
                    }`}
                  >
                    <img
                      src={it.thumbUrl}
                      alt={it.asset.name}
                      draggable={false}
                      className="w-full h-full object-cover"
                    />
                    <span
                      className={`absolute bottom-0 left-0 right-0 text-center text-[8px] font-semibold py-0.5 ${statusClass}`}
                    >
                      {statusLabel}
                    </span>
                  </button>
                  <button
                    type="button"
                    onClick={() => removeItem(it.id)}
                    title="Kuyruktan kaldır"
                    className="absolute -top-1 -right-1 w-4 h-4 rounded-full bg-zinc-950/90 border border-zinc-600 text-zinc-200 flex items-center justify-center opacity-70 hover:opacity-100 hover:bg-rose-600 hover:border-rose-500 transition"
                  >
                    <X className="w-2.5 h-2.5" />
                  </button>
                </div>
              );
            })}
          </div>
        )}

        {/* Fallback Info Banner */}
        {result?.usedFallback && (
          <div className="px-4 py-2 bg-amber-500/10 border-b border-amber-500/25 flex items-center gap-2 text-xs text-amber-200 shrink-0">
            <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0" />
            <span>
              Yerel Python AI servisi (`127.0.0.1:8000`) <strong>kapalı</strong> olduğu için bu fotoğraf{' '}
              <strong>Tarayıcı İçi Yedek Motor</strong> ile işlendi (Real-ESRGAN değil). Gerçek yapay zekâ
              sonucu için servisi başlatıp tekrar iyileştirin.
            </span>
          </div>
        )}

        {activeItem?.errorMsg && activeItem.status === 'error' && (
          <div className="px-4 py-2 bg-rose-500/10 border-b border-rose-500/25 flex items-center gap-3 text-xs text-rose-200 shrink-0">
            <span className="flex-1 min-w-0">{activeItem.errorMsg}</span>
            <button
              type="button"
              disabled={anyProcessing}
              onClick={() => void handleRunEnhance()}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-rose-600 hover:bg-rose-500 disabled:opacity-40 text-white text-[11px] font-semibold shrink-0 transition"
            >
              <RotateCcw className="w-3 h-3" />
              Tekrar Dene
            </button>
          </div>
        )}

        {loadError && (
          <div className="px-4 py-2 bg-rose-500/10 border-b border-rose-500/25 text-xs text-rose-200 shrink-0">
            {loadError}
          </div>
        )}

        {/* Main Viewer Area */}
        <div
          className={`flex-1 min-h-0 bg-checkerboard relative ${
            zoomMode === 'fit'
              ? 'flex items-center justify-center p-4 sm:p-6 overflow-hidden'
              : 'overflow-auto p-6'
          }`}
        >
          {!sourceAsset ? (
            <div
              onClick={() => fileInputRef.current?.click()}
              className={`max-w-lg w-full rounded-2xl border-2 border-dashed p-10 text-center cursor-pointer transition-all ${
                isDraggingOver
                  ? 'border-indigo-400 bg-indigo-500/10'
                  : 'border-zinc-800 bg-zinc-900/80 hover:border-zinc-700 hover:bg-zinc-900'
              }`}
            >
              <div className="w-12 h-12 rounded-2xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center mx-auto mb-4">
                <Sparkles className="w-6 h-6 text-indigo-400" />
              </div>
              <h2 className="text-base font-semibold text-zinc-100 mb-1">
                Doğal Yapay Zekâ Kalite Artırma
              </h2>
              <p className="text-xs text-zinc-400 leading-relaxed mb-4">
                Fotoğraflarınızı plastik veya yapay filtre görünümü oluşturmadan
                1x netleştirin ya da 2x / 4x yüksek çözünürlüğe büyütün.
              </p>
              <span className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium">
                <Upload className="w-3.5 h-3.5" />
                Fotoğraf Seçin veya Sürükleyin
              </span>
            </div>
          ) : (
            <div
              ref={compareContainerRef}
              onPointerDown={(e) => {
                if (!result) return;
                // Buttons inside the compare area (e.g. İptal on the processing overlay) must stay clickable
                if ((e.target as HTMLElement).closest('button, input, select, textarea, a')) return;
                e.currentTarget.setPointerCapture(e.pointerId);
                isDraggingSplitRef.current = true;
                updateSplitFromClientX(e.clientX);
              }}
              onPointerMove={(e) => {
                if (!isDraggingSplitRef.current || !result) return;
                updateSplitFromClientX(e.clientX);
              }}
              onPointerUp={() => {
                isDraggingSplitRef.current = false;
              }}
              onPointerCancel={() => {
                isDraggingSplitRef.current = false;
              }}
              style={
                zoomMode === 'fit'
                  ? {
                      aspectRatio: `${sourceAsset.width} / ${sourceAsset.height}`,
                      height:
                        sourceAsset.height >= sourceAsset.width ? '100%' : 'auto',
                      width:
                        sourceAsset.width > sourceAsset.height ? '100%' : 'auto',
                      maxHeight: '100%',
                      maxWidth: '100%',
                    }
                  : {
                      width: `${
                        (result ? result.width : sourceAsset.width) *
                        (zoomMode === '200' ? 2 : 1)
                      }px`,
                      height: `${
                        (result ? result.height : sourceAsset.height) *
                        (zoomMode === '200' ? 2 : 1)
                      }px`,
                    }
              }
              className={`relative shadow-2xl shadow-black/70 ring-1 ring-zinc-700/80 select-none ${
                result ? 'cursor-ew-resize touch-none' : ''
              } ${zoomMode !== 'fit' ? 'mx-auto' : ''}`}
            >
              {/* Base Layer: Enhanced (fit-sized in 'fit' mode to protect 2GB VRAM, full-res in 100%/200%) */}
              <img
                src={
                  result
                    ? zoomMode === 'fit'
                      ? result.previewFitUrl
                      : result.url
                    : zoomMode === 'fit' && activeItem?.srcFitUrl
                    ? activeItem.srcFitUrl
                    : sourceAsset.previewUrl
                }
                alt="Sonra"
                draggable={false}
                className="w-full h-full block object-contain pointer-events-none"
              />

              {/* Top Clipped Layer: Original ("Önce") when Result exists */}
              {result && (
                <>
                  <img
                    src={
                      zoomMode === 'fit' && activeItem?.srcFitUrl
                        ? activeItem.srcFitUrl
                        : sourceAsset.previewUrl
                    }
                    alt="Önce"
                    draggable={false}
                    style={{
                      clipPath: `inset(0 ${(100 - splitPct).toFixed(2)}% 0 0)`,
                    }}
                    className="absolute inset-0 w-full h-full block object-contain pointer-events-none"
                  />

                  {/* Split Vertical Handle */}
                  <div
                    style={{ left: `${splitPct}%` }}
                    className="absolute top-0 bottom-0 w-0.5 bg-white shadow-[0_0_10px_rgba(0,0,0,0.85)] pointer-events-none"
                  >
                    <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-8 h-8 rounded-full bg-zinc-950/90 border-2 border-white flex items-center justify-center shadow-lg">
                      <MoveHorizontal className="w-4 h-4 text-white" />
                    </div>
                  </div>

                  {/* Önce / Sonra Labels (no backdrop-blur over large textures) */}
                  <div className="absolute top-3 left-3 px-2.5 py-1 rounded-md bg-black/80 text-[11px] font-medium text-zinc-200 border border-white/10 pointer-events-none">
                    ÖNCE ({sourceAsset.width}×{sourceAsset.height})
                  </div>
                  <div className="absolute top-3 right-3 px-2.5 py-1 rounded-md bg-indigo-600/90 text-[11px] font-medium text-white border border-indigo-400/30 pointer-events-none">
                    SONRA ({result.width}×{result.height})
                  </div>
                </>
              )}

              {/* Processing Overlay — ONLY shown when the currently selected photo is processing (no backdrop-blur!) */}
              {isActiveProcessing && activeItem && (
                <div className="absolute inset-0 bg-zinc-950/85 flex flex-col items-center justify-center p-6 z-20">
                  <RefreshCcw className="w-8 h-8 text-indigo-400 animate-spin mb-3" />
                  <div className="text-sm font-semibold text-zinc-100 mb-1">
                    Doğal Kalite Artırma Uygulanıyor...
                  </div>
                  <div className="text-xs text-zinc-300 mb-3 text-center">
                    {activeItem.stageLabel || 'Cilt dokusu ve kenar doğallığı korunarak işleniyor'} (
                    %{Math.round(activeItem.progressPct)})
                  </div>
                  {activeItem.stageLabel.startsWith('Yüz onarım modeli ilk kez') && (
                    <div className="text-[11px] text-amber-200 bg-amber-500/10 border border-amber-500/30 rounded-lg px-3 py-2 mb-3 text-center max-w-sm">
                      Yüz içeren ilk fotoğraf: yüz onarım modeli TencentARC'ın resmi sayfasından indirilip
                      bilgisayarınızda hazırlanıyor. Bu yalnızca bir kez olur ve 5-10 dakika sürebilir.
                      Lütfen pencereyi kapatmayın.
                    </div>
                  )}
                  <div className="text-[11px] text-zinc-400 mb-4 text-center max-w-xs">
                    Real-ESRGAN işlemcide çalışır; diğer hazır fotoğraflara üstteki kuyruktan
                    serbestçe bakabilirsiniz.
                  </div>
                  <div className="w-64 h-2 rounded-full bg-zinc-800 overflow-hidden mb-4">
                    <div
                      style={{ width: `${activeItem.progressPct}%` }}
                      className="h-full bg-gradient-to-r from-indigo-500 to-violet-500 transition-all duration-200"
                    />
                  </div>
                  <button
                    type="button"
                    onClick={handleCancelQueue}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-600/90 hover:bg-rose-500 text-white text-xs font-semibold transition"
                  >
                    <Square className="w-3 h-3" />
                    Durdur (İptal)
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Bottom Quick Zoom / Compare Hint */}
        {result && (
          <div className="min-h-10 py-1.5 px-4 border-t border-zinc-800/80 bg-zinc-900/70 flex flex-wrap items-center justify-between gap-2 text-[11px] text-zinc-400 shrink-0">
            <span className="flex items-center gap-1.5 min-w-0">
              <ZoomIn className="w-3.5 h-3.5 text-indigo-400 shrink-0" />
              <span>
                Karşılaştırma çizgisini sürükleyin veya ok tuşlarıyla kaydırın.
              </span>
            </span>
            <div className="flex items-center gap-2 shrink-0">
              {(scale >= 2 || (sourceAsset && result.width > sourceAsset.width)) &&
                zoomMode === 'fit' && (
                  <button
                    type="button"
                    onClick={() => setZoomMode('100')}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-600/25 hover:bg-indigo-600/40 text-indigo-200 border border-indigo-500/40 text-[11px] font-medium transition"
                  >
                    <ZoomIn className="w-3 h-3 shrink-0" />
                    Tam piksel AI farkını yakından görmek için %100 Yakınlaştır
                  </button>
                )}
              {result.facesProtected > 0 && (
                <span className="text-emerald-300 hidden xl:inline">
                  {result.facesProtected} yüz bölgesi doğal koruma altında işlendi
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Right Controls Sidebar */}
      <aside className="w-full lg:w-[340px] xl:w-96 max-h-[46vh] lg:max-h-none shrink-0 border-t lg:border-t-0 lg:border-l border-zinc-800/90 bg-zinc-900/95 overflow-y-auto p-4 space-y-5">
        {/* 1. Scale Factor */}
        <section className="space-y-2.5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            1. Çözünürlük Ölçeği
          </h3>
          <div className="grid grid-cols-3 gap-2">
            {(
              [
                { val: 1, title: '1x Doğal', sub: 'Netleştirme' },
                { val: 2, title: '2x Süper', sub: 'Önerilen HD' },
                { val: 4, title: '4x Ultra', sub: 'Maks. Boyut' },
              ] as { val: 1 | 2 | 4; title: string; sub: string }[]
            ).map((opt) => (
              <button
                key={opt.val}
                type="button"
                onClick={() => setScale(opt.val)}
                className={`p-2.5 rounded-xl border text-center transition ${
                  scale === opt.val
                    ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100'
                    : 'bg-zinc-950/70 border-zinc-800 text-zinc-300 hover:border-zinc-700'
                }`}
              >
                <div className="text-xs font-semibold">{opt.title}</div>
                <div className="text-[10px] text-zinc-400">{opt.sub}</div>
              </button>
            ))}
          </div>
        </section>

        {items.length > 1 && (
          <label className="flex items-center justify-between gap-2 p-2.5 rounded-xl bg-zinc-950/80 border border-zinc-800 cursor-pointer">
            <div>
              <div className="text-xs font-medium text-zinc-200">Ayarları tüm fotoğraflara uygula</div>
              <div className="text-[10px] text-zinc-400">
                {applyToAll
                  ? 'Açık: yaptığın değişiklik bütün fotoğraflara gider.'
                  : 'Kapalı: ayarlar yalnızca seçili fotoğrafa aittir.'}
              </div>
            </div>
            <input
              type="checkbox"
              checked={applyToAll}
              onChange={toggleApplyToAll}
              className="w-4 h-4 accent-indigo-500 shrink-0"
            />
          </label>
        )}

        {/* Mini-AI: automatic settings from photo analysis (learns from the user's final choices) */}
        <section className="space-y-1.5 pt-2 border-t border-zinc-800/80">
          <button
            type="button"
            onClick={() => void handleAutoTune()}
            disabled={!activeItem || autoBusy}
            className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-gradient-to-r from-fuchsia-600/80 to-indigo-600/80 hover:from-fuchsia-500 hover:to-indigo-500 disabled:opacity-40 text-white text-xs font-semibold"
          >
            <Sparkles className="w-4 h-4" />
            {autoBusy ? 'Analiz ediliyor…' : 'Otomatik Ayar (AI analiz)'}
          </button>
          {autoSummary && <div className="text-[10px] text-zinc-400 leading-snug">{autoSummary}</div>}
        </section>

        {/* 2. Enhancement Mode Presets */}
        <section className="space-y-2 pt-2 border-t border-zinc-800/80">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            2. İyileştirme Karakteri
          </h3>
          <div className="space-y-1.5">
            {ENHANCE_PRESETS.map((p) => {
              const active = mode === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => applyPreset(p)}
                  className={`w-full p-2.5 rounded-xl border text-left transition ${
                    active
                      ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100'
                      : 'bg-zinc-950/70 border-zinc-800 text-zinc-300 hover:border-zinc-700'
                  }`}
                >
                  <div className="text-xs font-semibold">{p.label}</div>
                  <div className="text-[11px] text-zinc-400">{p.desc}</div>
                </button>
              );
            })}
          </div>
        </section>

        {/* 3. Naturalness & Detail Sliders */}
        <section className="space-y-3.5 pt-2 border-t border-zinc-800/80">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            3. Doğallık & İnce Ayarlar
          </h3>

          {/* Naturalness */}
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-200 font-medium">Doğallık Koruma</span>
              <span className="font-mono text-indigo-300">%{naturalness}</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={naturalness}
              onChange={(e) => setNaturalness(Number(e.target.value))}
              onDoubleClick={() => setNaturalness(75)}
              title="Çift tıklayarak sıfırla (%75)"
              className="w-full"
            />
            <p className="text-[10px] text-zinc-500 flex items-center gap-1">
              <Info className="w-3 h-3 shrink-0" />
              Yüksek değerler yapay/plastik görünümü ve aşırı keskinliği engeller.
            </p>
          </div>

          {/* Sharpen / Deblur */}
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-300">Bulanıklık Azaltma / Netlik</span>
              <span className="font-mono text-zinc-400">%{sharpen}</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={sharpen}
              onChange={(e) => setSharpen(Number(e.target.value))}
              onDoubleClick={() => setSharpen(30)}
              title="Çift tıklayarak sıfırla (%30)"
              className="w-full"
            />
          </div>

          {/* Denoise */}
          <div className="space-y-1">
            <div className="flex justify-between text-xs">
              <span className="text-zinc-300">Gürültü Temizleme (Denoise)</span>
              <span className="font-mono text-zinc-400">%{denoise}</span>
            </div>
            <input
              type="range"
              min={0}
              max={100}
              value={denoise}
              onChange={(e) => setDenoise(Number(e.target.value))}
              onDoubleClick={() => setDenoise(35)}
              title="Çift tıklayarak sıfırla (%35)"
              className="w-full"
            />
          </div>

          <p className="text-[10px] text-zinc-500">
            İpucu: R tuşu Doğal Dokunuş ön ayarına sıfırlar; karşılaştırma görseli açıkken ok tuşları Önce/Sonra çizgisini kaydırır (Shift = 10px).
          </p>

          {/* Face Protection Toggle */}
          <label className="flex items-center justify-between gap-2 p-2.5 rounded-xl bg-zinc-950/80 border border-zinc-800 cursor-pointer">
            <div className="flex items-center gap-2">
              <UserCheck className="w-4 h-4 text-emerald-400 shrink-0" />
              <div>
                <div className="text-xs font-medium text-zinc-200">
                  Doğal Yüz & Cilt Koruma
                </div>
                <div className="text-[10px] text-zinc-400">
                  Ten dokusunda sert kontur oluşmasını önler (bulanık yüzler her modda GFPGAN ile netleşir)
                </div>
              </div>
            </div>
            <input
              type="checkbox"
              checked={faceProtect}
              onChange={(e) => setFaceProtect(e.target.checked)}
              className="w-4 h-4 accent-indigo-500 rounded cursor-pointer"
            />
          </label>
        </section>

        {/* 4. Run & Export */}
        <section className="space-y-3 pt-2 border-t border-zinc-800/80">
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => setOutputFormat('png')}
              className={`py-1.5 px-3 rounded-lg border text-xs font-medium transition ${
                outputFormat === 'png'
                  ? 'bg-indigo-600/20 border-indigo-500 text-indigo-200'
                  : 'bg-zinc-950 border-zinc-800 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              PNG (Kayıpsız)
            </button>
            <button
              type="button"
              onClick={() => setOutputFormat('jpeg')}
              className={`py-1.5 px-3 rounded-lg border text-xs font-medium transition ${
                outputFormat === 'jpeg'
                  ? 'bg-indigo-600/20 border-indigo-500 text-indigo-200'
                  : 'bg-zinc-950 border-zinc-800 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              JPG (%{jpegQuality})
            </button>
          </div>

          {outputFormat === 'jpeg' && (
            <input
              type="range"
              min={70}
              max={100}
              value={jpegQuality}
              onChange={(e) => setJpegQuality(Number(e.target.value))}
              onDoubleClick={() => setJpegQuality(92)}
              title="Çift tıklayarak sıfırla (%92)"
              className="w-full"
            />
          )}

          <button
            type="button"
            disabled={!sourceAsset || anyProcessing}
            onClick={() => void handleRunEnhance()}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm shadow-indigo-600/30 transition"
          >
            <Sparkles className="w-4 h-4" />
            {isActiveProcessing
              ? `İşleniyor (%${Math.round(activeItem?.progressPct ?? 0)})...`
              : anyProcessing
              ? 'Kuyruk İşleniyor...'
              : activeItem?.status === 'error'
              ? 'Tekrar Dene'
              : result
              ? 'Yeni Ayarlarla Tekrar İyileştir'
              : 'Kaliteyi Artır'}
          </button>

          {items.length > 1 && (
            <button
              type="button"
              disabled={anyProcessing}
              onClick={() => void handleRunAllEnhance()}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-gradient-to-r from-violet-600 to-fuchsia-600 hover:from-violet-500 hover:to-fuchsia-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm shadow-violet-600/30 transition"
            >
              <Sparkles className="w-4 h-4" />
              {isBatchProcessing && batchInfo
                ? `Kuyruk İşleniyor (${batchInfo.idx}/${batchInfo.total})`
                : `Tüm Fotoğrafların Kalitesini Artır (${items.length} Fotoğraf)`}
            </button>
          )}

          {anyProcessing && (
            <button
              type="button"
              onClick={handleCancelQueue}
              className="w-full flex items-center justify-center gap-2 py-2 px-4 rounded-xl bg-rose-600/20 hover:bg-rose-600/35 border border-rose-500/40 text-rose-200 text-xs font-semibold transition"
            >
              <Square className="w-3.5 h-3.5" />
              İşlemi Durdur (İptal)
            </button>
          )}

          {result && (
            <button
              type="button"
              onClick={handleDownloadResult}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold shadow-sm transition"
            >
              <Download className="w-4 h-4" />
              İyileştirilmiş Görseli İndir ({result.width}×{result.height})
            </button>
          )}

          {items.length > 1 && readyItems.length > 0 && (
            <>
              <button
                type="button"
                onClick={handleDownloadAllSeparately}
                className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-emerald-700 hover:bg-emerald-600 text-white text-xs font-semibold shadow-sm transition"
              >
                <Download className="w-4 h-4" />
                Tümünü Ayrı Ayrı İndir ({readyItems.length})
              </button>
              <button
                type="button"
                onClick={() => void handleDownloadAllZip()}
                className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-zinc-800 hover:bg-zinc-700 border border-zinc-700 text-white text-xs font-semibold transition"
              >
                <Download className="w-4 h-4" />
                Tümünü .ZIP İndir
              </button>
              <button
                type="button"
                onClick={handleTransferAllToPost}
                className="w-full flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
              >
                <span>Tümünü Post Editörüne Aktar</span>
                <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
              </button>
            </>
          )}
        </section>

        {/* 5. Module Transfer */}
        {sourceAsset && (
          <section className="space-y-1.5 pt-2 border-t border-zinc-800/80">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Diğer Modüle Aktar {result ? '(İyileştirilmiş)' : '(Orijinal)'}
            </h3>
            <button
              type="button"
              onClick={() => handleTransferResult('crop')}
              className="w-full flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
            >
              <span>Boyutlandır & Kırp Modülüne Aktar</span>
              <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
            </button>
            <button
              type="button"
              onClick={() => handleTransferResult('post')}
              className="w-full flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
            >
              <span>Post Editörüne Aktar</span>
              <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
            </button>
            <button
              type="button"
              onClick={() => handleTransferResult('story')}
              className="w-full flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
            >
              <span>Story Stüdyosuna Aktar</span>
              <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
            </button>
          </section>
        )}
      </aside>
    </div>
  );
};
