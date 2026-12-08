import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import smartcrop from 'smartcrop';
import JSZip from 'jszip';
import {
  Upload,
  Sparkles,
  RotateCcw,
  RotateCw,
  Grid3X3,
  Download,
  FolderArchive,
  Trash2,
  Plus,
  ZoomIn,
  ArrowRight,
  Focus,
  RefreshCcw,
  LayoutGrid,
  Maximize2,
  Copy,
  Files,
} from 'lucide-react';
import { ExportFormat, ModuleId, TransferredAsset } from '../types/studio';
import { setTargetSize } from '../utils/transferHints';
import {
  IMAGE_ACCEPT_ATTR,
  LoadedImageAsset,
  isSupportedImageFile,
  loadImageAsset,
  stripExtension,
} from '../utils/imageLoader';
import {
  canvasToBlobAsync,
  canvasToFile,
  clampCanvasDimensions,
  prepareHighQualitySource,
  triggerBlobDownload,
} from '../utils/canvasExport';

interface CropPreset {
  id: string;
  label: string;
  subLabel: string;
  width: number;
  height: number;
}

const CROP_PRESETS: CropPreset[] = [
  { id: '4:5', label: '4:5 Dikey Post', subLabel: '1080×1350', width: 1080, height: 1350 },
  { id: '3:4', label: '3:4 Portre Post', subLabel: '1080×1440', width: 1080, height: 1440 },
  { id: '1:1', label: '1:1 Kare Post', subLabel: '1080×1080', width: 1080, height: 1080 },
  { id: '4:3', label: '4:3 Yatay Post', subLabel: '1440×1080', width: 1440, height: 1080 },
  { id: '9:16', label: '9:16 Story', subLabel: '1080×1920', width: 1080, height: 1920 },
  { id: 'original', label: 'Orijinal Boyut', subLabel: 'HEIC → JPG/PNG', width: 1080, height: 1080 },
  { id: 'custom', label: 'Özel Çözünürlük', subLabel: 'Genişlik×Yükseklik', width: 1200, height: 1500 },
  { id: 'free', label: 'Serbest Kırp', subLabel: 'Kenarları sürükle', width: 1080, height: 1080 },
];

/** "Serbest Kırp": how much is cut off each side, as a fraction of the (rotated) photo. */
interface FreeCrop {
  l: number;
  t: number;
  r: number;
  b: number;
}
const NO_CROP: FreeCrop = { l: 0, t: 0, r: 0, b: 0 };
const FREE_MIN_PART = 0.05; // the kept area is never thinner than 5% of the photo

function rotatedSize(item: { asset: { width: number; height: number }; rotation90: number }) {
  const swapped = Math.abs(item.rotation90) % 180 === 90;
  return swapped
    ? { w: item.asset.height, h: item.asset.width }
    : { w: item.asset.width, h: item.asset.height };
}

/** Kept area of a free crop in rotated-photo pixels. */
function freeCropRect(item: CropItemState) {
  const { w, h } = rotatedSize(item);
  const c = item.crop ?? NO_CROP;
  const x0 = Math.round(c.l * w);
  const y0 = Math.round(c.t * h);
  const x1 = Math.max(x0 + 1, Math.round((1 - c.r) * w));
  const y1 = Math.max(y0 + 1, Math.round((1 - c.b) * h));
  return { x0, y0, w: x1 - x0, h: y1 - y0, fullW: w, fullH: h };
}

interface CropItemState {
  asset: LoadedImageAsset;
  zoom: number;      // 1.0 .. 4.0
  panX: number;      // In target logical pixels
  panY: number;      // In target logical pixels
  rotation90: number; // 0 | 90 | 180 | 270
  fineAngle: number; // -45 .. +45 degrees
  brightness: number; // -100 .. 100
  contrast: number;   // -100 .. 100
  saturation: number; // -100 .. 100
  smartBadge?: string;
  /** Each photo keeps its OWN output format (changing one photo no longer resizes all of them). */
  presetId: string;
  customW: number;
  customH: number;
  /** Only for presetId 'free' */
  crop?: FreeCrop;
}

const DEFAULT_PRESET_ID = '4:5';
const DEFAULT_CUSTOM_W = 1080;
const DEFAULT_CUSTOM_H = 1350;

type CropViewMode = 'single' | 'grid';

interface CropModuleProps {
  incomingAsset: TransferredAsset | null;
  onConsumeIncoming: () => void;
  onTransferToModule: (target: ModuleId, fileOrFiles: File | File[]) => void;
  backendOnline: boolean;
}

function computeCoverGeometry(
  srcW: number,
  srcH: number,
  targetW: number,
  targetH: number,
  rotation90: number,
  fineAngle: number,
  zoom: number
) {
  const swapped = Math.abs(rotation90) % 180 === 90;
  const effW = swapped ? srcH : srcW;
  const effH = swapped ? srcW : srcH;

  const rad = (Math.abs(fineAngle) * Math.PI) / 180;
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  // Required bounding size so tilted frame never exposes empty corners
  const reqW = targetW * cosA + targetH * sinA;
  const reqH = targetW * sinA + targetH * cosA;

  const minCoverScale = Math.max(reqW / Math.max(1, effW), reqH / Math.max(1, effH));
  const safeZoom = Math.max(1, Math.min(4, zoom));
  const scale = minCoverScale * safeZoom;

  const maxPanX = Math.max(0, (effW * scale - reqW) / 2);
  const maxPanY = Math.max(0, (effH * scale - reqH) / 2);

  return {
    minCoverScale,
    scale,
    maxPanX,
    maxPanY,
  };
}

function clampPan(
  panX: number,
  panY: number,
  srcW: number,
  srcH: number,
  targetW: number,
  targetH: number,
  rotation90: number,
  fineAngle: number,
  zoom: number
): { panX: number; panY: number } {
  const { maxPanX, maxPanY } = computeCoverGeometry(
    srcW,
    srcH,
    targetW,
    targetH,
    rotation90,
    fineAngle,
    zoom
  );
  return {
    panX: Math.max(-maxPanX, Math.min(maxPanX, panX)),
    panY: Math.max(-maxPanY, Math.min(maxPanY, panY)),
  };
}

function renderCropItemToCanvas(
  canvas: HTMLCanvasElement,
  item: CropItemState,
  logicalTargetW: number,
  logicalTargetH: number,
  useMultiStepDownscale: boolean
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  const outW = canvas.width;
  const outH = canvas.height;
  const renderRatio = outW / Math.max(1, logicalTargetW);

  if (item.presetId === 'free') {
    // Real pixels 1:1, only the kept area: no zoom, no stretching
    const r = freeCropRect(item);
    const s = renderRatio * (logicalTargetW / Math.max(1, r.w));
    ctx.save();
    ctx.fillStyle = '#09090b';
    ctx.fillRect(0, 0, outW, outH);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    if (item.brightness !== 0 || item.contrast !== 0 || item.saturation !== 0) {
      ctx.filter = `brightness(${100 + item.brightness}%) contrast(${100 + item.contrast}%) saturate(${100 + item.saturation}%)`;
    }
    const prepared = useMultiStepDownscale
      ? prepareHighQualitySource(item.asset.drawable, item.asset.width, item.asset.height, item.asset.width * s, item.asset.height * s)
      : { drawable: item.asset.drawable, width: item.asset.width, height: item.asset.height };
    const k = s * (item.asset.width / Math.max(1, prepared.width));
    ctx.translate((r.fullW / 2 - r.x0) * s, (r.fullH / 2 - r.y0) * s);
    ctx.rotate((((item.rotation90 + item.fineAngle) % 360) * Math.PI) / 180);
    ctx.scale(k, k);
    ctx.drawImage(prepared.drawable, -prepared.width / 2, -prepared.height / 2, prepared.width, prepared.height);
    ctx.restore();
    return;
  }

  ctx.save();
  ctx.clearRect(0, 0, outW, outH);
  ctx.fillStyle = '#09090b';
  ctx.fillRect(0, 0, outW, outH);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';

  const { scale: logicalScale } = computeCoverGeometry(
    item.asset.width,
    item.asset.height,
    logicalTargetW,
    logicalTargetH,
    item.rotation90,
    item.fineAngle,
    item.zoom
  );

  const clamped = clampPan(
    item.panX,
    item.panY,
    item.asset.width,
    item.asset.height,
    logicalTargetW,
    logicalTargetH,
    item.rotation90,
    item.fineAngle,
    item.zoom
  );

  const physicalImageScale = logicalScale * renderRatio;
  const approxDestW = item.asset.width * physicalImageScale;
  const approxDestH = item.asset.height * physicalImageScale;

  const prepared = useMultiStepDownscale
    ? prepareHighQualitySource(
        item.asset.drawable,
        item.asset.width,
        item.asset.height,
        approxDestW,
        approxDestH
      )
    : {
        drawable: item.asset.drawable,
        width: item.asset.width,
        height: item.asset.height,
      };

  const sourceCompensation = item.asset.width / Math.max(1, prepared.width);
  const finalScale = physicalImageScale * sourceCompensation;
  const totalRad = (((item.rotation90 + item.fineAngle) % 360) * Math.PI) / 180;

  if (item.brightness !== 0 || item.contrast !== 0 || item.saturation !== 0) {
    ctx.filter = `brightness(${100 + item.brightness}%) contrast(${100 + item.contrast}%) saturate(${100 + item.saturation}%)`;
  }

  ctx.translate(outW / 2 + clamped.panX * renderRatio, outH / 2 + clamped.panY * renderRatio);
  ctx.rotate(totalRad);
  ctx.scale(finalScale, finalScale);
  ctx.drawImage(
    prepared.drawable,
    -prepared.width / 2,
    -prepared.height / 2,
    prepared.width,
    prepared.height
  );

  ctx.restore();
}

interface BatchCropCardProps {
  item: CropItemState;
  index: number;
  targetWidth: number;
  targetHeight: number;
  isActive: boolean;
  onSelect: () => void;
  onEnlarge: () => void;
  onRemove: () => void;
  onUpdate: (updater: (prev: CropItemState) => CropItemState) => void;
}

const BatchCropCard: React.FC<BatchCropCardProps> = ({
  item,
  index,
  targetWidth,
  targetHeight,
  isActive,
  onSelect,
  onEnlarge,
  onRemove,
  onUpdate,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    startClientX: number;
    startClientY: number;
    startPanX: number;
    startPanY: number;
  } | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const maxPreviewSide = 480;
    const scaleDown = Math.min(1, maxPreviewSide / Math.max(targetWidth, targetHeight));
    const pW = Math.max(48, Math.round(targetWidth * scaleDown));
    const pH = Math.max(48, Math.round(targetHeight * scaleDown));
    if (canvas.width !== pW || canvas.height !== pH) {
      canvas.width = pW;
      canvas.height = pH;
    }
    renderCropItemToCanvas(canvas, item, targetWidth, targetHeight, false);
  }, [item, targetWidth, targetHeight]);

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    // Clicks on the card's own buttons (rotate / enlarge / remove) must NOT start a pan-drag: pointer capture
    // would redirect the click to this container and the button would never fire.
    if ((e.target as HTMLElement).closest('button')) return;
    onSelect();
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPanX: item.panX,
      startPanY: item.panY,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dxLogical = (e.clientX - drag.startClientX) * (targetWidth / rect.width);
    const dyLogical = (e.clientY - drag.startClientY) * (targetHeight / rect.height);

    onUpdate((prev) => ({
      ...prev,
      panX: drag.startPanX + dxLogical,
      panY: drag.startPanY + dyLogical,
      smartBadge: 'Manuel Kadraj',
    }));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.pointerId === e.pointerId) {
      dragRef.current = null;
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.08 : -0.08;
    onUpdate((prev) => ({
      ...prev,
      zoom: Math.max(1, Math.min(4, Number((prev.zoom + delta).toFixed(2)))),
      smartBadge: 'Manuel Kadraj',
    }));
  };

  return (
    <div
      onClick={onSelect}
      className={`relative rounded-xl overflow-hidden border-2 bg-zinc-950 transition cursor-pointer ${
        isActive ? 'border-indigo-500 ring-2 ring-indigo-500/30' : 'border-zinc-800 hover:border-zinc-700'
      }`}
      style={{ width: '100%', maxWidth: 360, margin: '0 auto', alignSelf: 'start' }}
    >
      <div
        className="relative w-full touch-none cursor-grab active:cursor-grabbing"
        style={{ aspectRatio: `${targetWidth} / ${targetHeight}` }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={handlePointerUp}
        onWheel={handleWheel}
      >
        <canvas ref={canvasRef} className="w-full h-full block object-contain pointer-events-none" />

        <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[10px] font-mono text-zinc-200">
          #{index + 1}
        </span>

        <div
          className="absolute top-1.5 right-1.5 flex items-center gap-1 z-10"
          onPointerDown={(e) => e.stopPropagation()}
        >
          <button
            type="button"
            title="90° Döndür"
            onClick={(e) => {
              e.stopPropagation();
              onUpdate((prev) => ({
                ...prev,
                rotation90: (prev.rotation90 + 90) % 360,
                smartBadge: 'Manuel Kadraj',
              }));
            }}
            className="w-6 h-6 rounded bg-black/70 text-zinc-200 hover:text-indigo-300 flex items-center justify-center transition"
          >
            <RotateCw className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            title="Tekli Büyüt"
            onClick={(e) => {
              e.stopPropagation();
              onEnlarge();
            }}
            className="w-6 h-6 rounded bg-black/70 text-zinc-200 hover:text-indigo-300 flex items-center justify-center transition"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            title="Fotoğrafı Kaldır"
            onClick={(e) => {
              e.stopPropagation();
              onRemove();
            }}
            className="w-6 h-6 rounded bg-black/70 text-zinc-200 hover:text-rose-400 flex items-center justify-center transition"
          >
            ×
          </button>
        </div>

        {item.smartBadge && (
          <span className="absolute bottom-1.5 left-1.5 px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-emerald-300 truncate max-w-[calc(100%-12px)]">
            {item.smartBadge}
          </span>
        )}
      </div>
    </div>
  );
};

export const CropModule: React.FC<CropModuleProps> = ({
  incomingAsset,
  onConsumeIncoming,
  onTransferToModule,
  backendOnline,
}) => {
  const [items, setItems] = useState<CropItemState[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  // Defaults for NEWLY added photos (and the selection shown when no photo is loaded)
  const [defaultPresetId, setDefaultPresetId] = useState<string>(DEFAULT_PRESET_ID);
  const [defaultCustomW, setDefaultCustomW] = useState<number>(DEFAULT_CUSTOM_W);
  const [defaultCustomH, setDefaultCustomH] = useState<number>(DEFAULT_CUSTOM_H);
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [exportFormat, setExportFormat] = useState<ExportFormat>('jpeg');
  const [jpegQuality, setJpegQuality] = useState<number>(92);
  const [isDraggingOver, setIsDraggingOver] = useState<boolean>(false);
  const [busyMessage, setBusyMessage] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<CropViewMode>('single');
  const [applyToAll, setApplyToAll] = useState<boolean>(false);

  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const itemsRef = useRef<CropItemState[]>([]);
  itemsRef.current = items;
  const prevItemCountRef = useRef<number>(0);

  // Auto-switch to grid view the moment a second photo lands
  useEffect(() => {
    const prevCount = prevItemCountRef.current;
    prevItemCountRef.current = items.length;
    if (prevCount < 2 && items.length >= 2) {
      setViewMode('grid');
    }
  }, [items.length]);

  const dragStateRef = useRef<{
    pointerId: number;
    startClientX: number;
    startClientY: number;
    startPanX: number;
    startPanY: number;
  } | null>(null);

  // Cleanup object URLs & bitmaps on unmount
  useEffect(() => {
    return () => {
      itemsRef.current.forEach((it) => it.asset.dispose());
    };
  }, []);

  const activeItem = useMemo(
    () => items.find((it) => it.asset.id === activeId) ?? items[0] ?? null,
    [items, activeId]
  );

  const computeDimsForPreset = useCallback(
    (item: CropItemState | null, pid: string) => {
      if (pid === 'original' && item) {
        const swapped = Math.abs(item.rotation90) % 180 === 90;
        const w = swapped ? item.asset.height : item.asset.width;
        const h = swapped ? item.asset.width : item.asset.height;
        return clampCanvasDimensions(w, h);
      }
      if (pid === 'free' && item) {
        const r = freeCropRect(item);
        return clampCanvasDimensions(r.w, r.h);
      }
      if (pid === 'custom') {
        const cw = item ? item.customW : defaultCustomW;
        const ch = item ? item.customH : defaultCustomH;
        return clampCanvasDimensions(cw || 1080, ch || 1080);
      }
      const found = CROP_PRESETS.find((p) => p.id === pid) ?? CROP_PRESETS[0];
      return clampCanvasDimensions(found.width, found.height);
    },
    [defaultCustomW, defaultCustomH]
  );

  const getDimensionsForItem = useCallback(
    (item: CropItemState | null) => computeDimsForPreset(item, item ? item.presetId : defaultPresetId),
    [computeDimsForPreset, defaultPresetId]
  );

  const targetDimensions = useMemo(
    () => getDimensionsForItem(activeItem),
    [getDimensionsForItem, activeItem]
  );
  const previewDims = useMemo(() => {
    if (activeItem?.presetId === 'free') {
      // the big preview shows the WHOLE photo with the crop frame on top
      const { w, h } = rotatedSize(activeItem);
      return clampCanvasDimensions(w, h);
    }
    return getDimensionsForItem(activeItem);
  }, [getDimensionsForItem, activeItem]);
  const isFree = activeItem?.presetId === 'free';
  const freeDragRef = useRef<{ pointerId: number; edge: 'l' | 't' | 'r' | 'b' | 'move'; startX: number; startY: number; start: FreeCrop } | null>(null);

  // What the sidebar shows: the ACTIVE photo's own format
  const presetId = activeItem ? activeItem.presetId : defaultPresetId;
  const customWidth = activeItem ? activeItem.customW : defaultCustomW;
  const customHeight = activeItem ? activeItem.customH : defaultCustomH;

  const computeSmartFraming = useCallback(
    async (
      asset: LoadedImageAsset,
      targetW: number,
      targetH: number
    ): Promise<{ zoom: number; panX: number; panY: number; smartBadge: string }> => {
      let backendCrop: { x: number; y: number; width: number; height: number } | null = null;
      let backendFocus: { x: number; y: number } | null = null;
      let facesCount = 0;

      if (backendOnline) {
        try {
          const ctrl = new AbortController();
          const timer = setTimeout(() => ctrl.abort(), 2200);
          const fd = new FormData();
          fd.append('file', asset.file);
          fd.append('target_width', String(targetW));
          fd.append('target_height', String(targetH));
          const res = await fetch('/api/smart-crop', {
            method: 'POST',
            body: fd,
            signal: ctrl.signal,
          });
          clearTimeout(timer);
          if (res.ok) {
            const json = await res.json();
            if (json?.crop && json.crop.width > 0 && json.crop.height > 0) {
              backendCrop = json.crop;
            }
            if (json?.focus_point) {
              backendFocus = json.focus_point;
            }
            facesCount = Number(json?.faces_detected || 0);
          }
        } catch {
          // Fallback silently to local smartcrop
        }
      }

      let chosenRect = backendCrop;

      if (!chosenRect) {
        try {
          const boost = backendFocus
            ? [
                {
                  x: Math.max(0, backendFocus.x * asset.width - asset.width * 0.15),
                  y: Math.max(0, backendFocus.y * asset.height - asset.height * 0.15),
                  width: asset.width * 0.3,
                  height: asset.height * 0.3,
                  weight: 1.0,
                },
              ]
            : undefined;

          const scResult = await smartcrop.crop(asset.htmlImage, {
            width: targetW,
            height: targetH,
            minScale: 0.85,
            ruleOfThirds: true,
            boost,
          });
          chosenRect = scResult.topCrop;
        } catch {
          chosenRect = null;
        }
      }

      if (!chosenRect || chosenRect.width <= 0 || chosenRect.height <= 0) {
        return { zoom: 1, panX: 0, panY: 0, smartBadge: 'Merkez Odak' };
      }

      const { minCoverScale } = computeCoverGeometry(
        asset.width,
        asset.height,
        targetW,
        targetH,
        0,
        0,
        1
      );

      const desiredScale = Math.max(
        targetW / chosenRect.width,
        targetH / chosenRect.height
      );
      const zoom = Math.max(1, Math.min(2.5, desiredScale / Math.max(1e-6, minCoverScale)));
      const actualScale = minCoverScale * zoom;

      const cropCenterX = chosenRect.x + chosenRect.width / 2;
      const cropCenterY = chosenRect.y + chosenRect.height / 2;

      const rawPanX = -(cropCenterX - asset.width / 2) * actualScale;
      const rawPanY = -(cropCenterY - asset.height / 2) * actualScale;

      const clamped = clampPan(
        rawPanX,
        rawPanY,
        asset.width,
        asset.height,
        targetW,
        targetH,
        0,
        0,
        zoom
      );

      const badge =
        facesCount > 0
          ? `Akıllı Odak (${facesCount} Yüz Korundu)`
          : backendCrop
          ? 'AI Akıllı Kadraj'
          : 'Akıllı Odak';

      return {
        zoom: Number(zoom.toFixed(3)),
        panX: clamped.panX,
        panY: clamped.panY,
        smartBadge: badge,
      };
    },
    [backendOnline]
  );

  const addFiles = useCallback(
    async (files: File[]) => {
      const imageFiles = files.filter((f) => isSupportedImageFile(f));
      if (imageFiles.length === 0) return;

      const hasHeic = imageFiles.some((f) => /\.(heic|heif)$/i.test(f.name));
      setBusyMessage(
        hasHeic
          ? 'HEIC fotoğrafları dönüştürülüyor ve odak analizi yapılıyor...'
          : 'Fotoğraflar yükleniyor ve odak analizi yapılıyor...'
      );
      try {
        const newItems: CropItemState[] = [];
        for (const f of imageFiles) {
          try {
            const asset = await loadImageAsset(f);
            const newDims = computeDimsForPreset(null, defaultPresetId);
            const whole = defaultPresetId === 'original' || defaultPresetId === 'free';
            const itemTargetW = whole ? asset.width : newDims.width;
            const itemTargetH = whole ? asset.height : newDims.height;
            const smart =
              whole
                ? {
                    zoom: 1,
                    panX: 0,
                    panY: 0,
                    smartBadge: defaultPresetId === 'free' ? 'Serbest Kırp' : asset.wasHeic ? 'HEIC → Orijinal Boyut' : 'Orijinal Boyut',
                  }
                : await computeSmartFraming(asset, itemTargetW, itemTargetH);
            newItems.push({
              asset,
              zoom: smart.zoom,
              panX: smart.panX,
              panY: smart.panY,
              rotation90: 0,
              fineAngle: 0,
              brightness: 0,
              contrast: 0,
              saturation: 0,
              presetId: defaultPresetId,
              customW: defaultCustomW,
              customH: defaultCustomH,
              smartBadge:
                asset.wasHeic && !smart.smartBadge.startsWith('HEIC')
                  ? `HEIC • ${smart.smartBadge}`
                  : smart.smartBadge,
            });
          } catch (err) {
            console.warn('Görsel yüklenemedi:', f.name, err);
          }
        }

        if (newItems.length > 0) {
          setItems((prev) => [...prev, ...newItems]);
          setActiveId((prevId) => prevId ?? newItems[0].asset.id);
        }
      } finally {
        setBusyMessage(null);
      }
    },
    [computeSmartFraming, computeDimsForPreset, defaultPresetId, defaultCustomW, defaultCustomH]
  );

  // Handle incoming transferred asset(s) from another module
  useEffect(() => {
    if (!incomingAsset) return;
    const filesToLoad = incomingAsset.files?.length ? incomingAsset.files : [incomingAsset.file];
    onConsumeIncoming();
    void addFiles(filesToLoad);
  }, [incomingAsset, onConsumeIncoming, addFiles]);

  // Re-clamp pans whenever a photo's own target dimensions change
  const itemsDimsKey = items.map((it) => `${it.presetId}:${it.customW}x${it.customH}`).join('|');
  useEffect(() => {
    setItems((prev) => {
      let changed = false;
      const next = prev.map((it) => {
        const dims = getDimensionsForItem(it);
        const clamped = clampPan(
          it.panX,
          it.panY,
          it.asset.width,
          it.asset.height,
          dims.width,
          dims.height,
          it.rotation90,
          it.fineAngle,
          it.zoom
        );
        if (clamped.panX === it.panX && clamped.panY === it.panY) return it;
        changed = true;
        return { ...it, panX: clamped.panX, panY: clamped.panY };
      });
      return changed ? next : prev;
    });
  }, [itemsDimsKey, getDimensionsForItem]);

  // Draw active preview canvas
  useEffect(() => {
    const canvas = previewCanvasRef.current;
    if (!canvas || !activeItem) return;

    // Cap preview buffer to ~1280px max edge for buttery 60fps interaction
    const maxPreviewSide = 1280;
    const scaleDown = Math.min(
      1,
      maxPreviewSide / Math.max(previewDims.width, previewDims.height)
    );
    const pW = Math.max(64, Math.round(previewDims.width * scaleDown));
    const pH = Math.max(64, Math.round(previewDims.height * scaleDown));

    if (canvas.width !== pW || canvas.height !== pH) {
      canvas.width = pW;
      canvas.height = pH;
    }

    renderCropItemToCanvas(
      canvas,
      activeItem.presetId === 'free' ? { ...activeItem, crop: NO_CROP } : activeItem,
      previewDims.width,
      previewDims.height,
      false
    );
    // `viewMode`: the single-view canvas is re-mounted when coming back from the grid ("Tekli Büyüt"), so it
    // must be redrawn even if the active photo itself did not change.
  }, [activeItem, previewDims.width, previewDims.height, viewMode]);

  const updateItemById = useCallback(
    (id: string, updater: (prev: CropItemState) => CropItemState) => {
      setItems((prev) =>
        prev.map((it) => {
          if (it.asset.id !== id) return it;
          const updated = updater(it);
          const dims = getDimensionsForItem(updated);
          const clamped = clampPan(
            updated.panX,
            updated.panY,
            updated.asset.width,
            updated.asset.height,
            dims.width,
            dims.height,
            updated.rotation90,
            updated.fineAngle,
            updated.zoom
          );
          return { ...updated, panX: clamped.panX, panY: clamped.panY };
        })
      );
    },
    [getDimensionsForItem]
  );

  const updateActiveItem = (updater: (prev: CropItemState) => CropItemState) => {
    if (!activeItem) return;
    updateItemById(activeItem.asset.id, updater);
  };

  // Applies an updater to every loaded photo when the batch toggle is on, else only the active one
  const applyUpdateToTargets = useCallback(
    (updater: (prev: CropItemState) => CropItemState) => {
      if (!activeItem) return;
      if (applyToAll && items.length > 1) {
        setItems((prev) =>
          prev.map((it) => {
            const updated = updater(it);
            const dims = getDimensionsForItem(updated);
            const clamped = clampPan(
              updated.panX,
              updated.panY,
              updated.asset.width,
              updated.asset.height,
              dims.width,
              dims.height,
              updated.rotation90,
              updated.fineAngle,
              updated.zoom
            );
            return { ...updated, panX: clamped.panX, panY: clamped.panY };
          })
        );
      } else {
        updateActiveItem(updater);
      }
    },
    [activeItem, applyToAll, items.length, getDimensionsForItem]
  );

  const handleCopyActiveToAll = () => {
    if (!activeItem || items.length <= 1) return;
    const { zoom, fineAngle, rotation90, panX, panY, brightness, contrast, saturation } = activeItem;
    const format = { presetId: activeItem.presetId, customW: activeItem.customW, customH: activeItem.customH };
    setItems((prev) =>
      prev.map((it) => {
        if (it.asset.id === activeItem.asset.id) return it;
        const itDims = getDimensionsForItem({ ...it, ...format });
        const clamped = clampPan(
          panX,
          panY,
          it.asset.width,
          it.asset.height,
          itDims.width,
          itDims.height,
          rotation90,
          fineAngle,
          zoom
        );
        return {
          ...it,
          ...format,
          zoom,
          fineAngle,
          rotation90,
          panX: clamped.panX,
          panY: clamped.panY,
          brightness,
          contrast,
          saturation,
          smartBadge: 'Manuel Kadraj (Kopyalandı)',
        };
      })
    );
  };

  // Format change: only the ACTIVE photo, or every photo when "Tüm Fotoğraflara Uygula" is on.
  const reframeItems = useCallback(
    async (
      targetIds: Set<string>,
      patch: (it: CropItemState) => Partial<CropItemState>,
      label: string
    ) => {
      const targets = items.filter((it) => targetIds.has(it.asset.id));
      if (targets.length === 0) return;
      setBusyMessage(`${label} (0/${targets.length})...`);
      try {
        const updatedById = new Map<string, CropItemState>();
        for (let i = 0; i < targets.length; i++) {
          setBusyMessage(`${label} (${i + 1}/${targets.length})...`);
          const base = { ...targets[i], ...patch(targets[i]) } as CropItemState;
          if (base.presetId === 'free') {
            updatedById.set(base.asset.id, {
              ...base,
              rotation90: 0,
              fineAngle: 0,
              zoom: 1,
              panX: 0,
              panY: 0,
              crop: { ...NO_CROP },
              smartBadge: 'Serbest Kırp',
            });
            continue;
          }
          if (base.presetId === 'original') {
            updatedById.set(base.asset.id, {
              ...base,
              rotation90: 0,
              fineAngle: 0,
              zoom: 1,
              panX: 0,
              panY: 0,
              smartBadge: base.asset.wasHeic ? 'HEIC → Orijinal Boyut' : 'Orijinal Boyut',
            });
            continue;
          }
          const dims = computeDimsForPreset(base, base.presetId);
          const smart = await computeSmartFraming(base.asset, dims.width, dims.height);
          updatedById.set(base.asset.id, {
            ...base,
            rotation90: 0,
            fineAngle: 0,
            zoom: smart.zoom,
            panX: smart.panX,
            panY: smart.panY,
            smartBadge: base.asset.wasHeic ? `HEIC • ${smart.smartBadge}` : smart.smartBadge,
          });
        }
        setItems((prev) => prev.map((it) => updatedById.get(it.asset.id) ?? it));
      } finally {
        setBusyMessage(null);
      }
    },
    [items, computeDimsForPreset, computeSmartFraming]
  );

  const formatTargetIds = useCallback((): Set<string> => {
    if (applyToAll) return new Set(items.map((it) => it.asset.id));
    return new Set(activeItem ? [activeItem.asset.id] : []);
  }, [applyToAll, items, activeItem]);

  const handlePresetChange = useCallback(
    async (newPresetId: string) => {
      setDefaultPresetId(newPresetId);
      await reframeItems(
        formatTargetIds(),
        () => ({ presetId: newPresetId }),
        applyToAll ? 'Tüm fotoğraflar yeni formata uyarlanıyor' : 'Fotoğraf yeni formata uyarlanıyor'
      );
    },
    [reframeItems, formatTargetIds, applyToAll]
  );

  const handleCustomSizeChange = (axis: 'w' | 'h', value: number) => {
    const v = Math.max(16, value || 1080);
    if (axis === 'w') setDefaultCustomW(v);
    else setDefaultCustomH(v);
    const ids = formatTargetIds();
    setItems((prev) =>
      prev.map((it) =>
        ids.has(it.asset.id) ? { ...it, ...(axis === 'w' ? { customW: v } : { customH: v }) } : it
      )
    );
  };

  // "Sıfırla": back to the default 4:5 format, no rotation, no colour changes, fresh smart framing.
  const handleResetAll = async () => {
    setDefaultPresetId(DEFAULT_PRESET_ID);
    setDefaultCustomW(DEFAULT_CUSTOM_W);
    setDefaultCustomH(DEFAULT_CUSTOM_H);
    await reframeItems(
      formatTargetIds(),
      () => ({
        presetId: DEFAULT_PRESET_ID,
        customW: DEFAULT_CUSTOM_W,
        customH: DEFAULT_CUSTOM_H,
        brightness: 0,
        contrast: 0,
        saturation: 0,
      }),
      applyToAll ? 'Tüm fotoğraflar sıfırlanıyor' : 'Fotoğraf sıfırlanıyor'
    );
  };

  // Keyboard ergonomics: arrow keys nudge pan, R rotates, Shift = larger step
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName;
      if (tag === 'INPUT' || tag === 'TEXTAREA' || target?.isContentEditable) return;
      if (!activeItem) return;

      if (
        e.key === 'ArrowLeft' ||
        e.key === 'ArrowRight' ||
        e.key === 'ArrowUp' ||
        e.key === 'ArrowDown'
      ) {
        e.preventDefault();
        const step = e.shiftKey ? 10 : 2;
        const dx = e.key === 'ArrowLeft' ? -step : e.key === 'ArrowRight' ? step : 0;
        const dy = e.key === 'ArrowUp' ? -step : e.key === 'ArrowDown' ? step : 0;
        updateActiveItem((it) => ({
          ...it,
          panX: it.panX + dx,
          panY: it.panY + dy,
          smartBadge: 'Manuel Kadraj (Klavye)',
        }));
      } else if (e.key === 'r' || e.key === 'R') {
        e.preventDefault();
        updateActiveItem((it) => ({
          ...it,
          rotation90: e.shiftKey ? (it.rotation90 - 90 + 360) % 360 : (it.rotation90 + 90) % 360,
          smartBadge: 'Manuel Kadraj (Klavye)',
        }));
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  });

  const handleAutoCropActive = async () => {
    if (!activeItem) return;
    setBusyMessage('Akıllı odak hesaplanıyor...');
    try {
      const smart = await computeSmartFraming(
        activeItem.asset,
        targetDimensions.width,
        targetDimensions.height
      );
      updateActiveItem((it) => ({
        ...it,
        rotation90: 0,
        fineAngle: 0,
        zoom: smart.zoom,
        panX: smart.panX,
        panY: smart.panY,
        smartBadge: smart.smartBadge,
      }));
    } finally {
      setBusyMessage(null);
    }
  };

  const handleAutoCropAll = async () => {
    if (items.length === 0) return;
    setBusyMessage(`Tüm fotoğraflara akıllı kadraj uygulanıyor (0/${items.length})...`);
    try {
      const updatedList: CropItemState[] = [];
      for (let i = 0; i < items.length; i++) {
        setBusyMessage(`Tüm fotoğraflara akıllı kadraj uygulanıyor (${i + 1}/${items.length})...`);
        const it = items[i];
        const itDims = getDimensionsForItem(it);
        const smart = await computeSmartFraming(it.asset, itDims.width, itDims.height);
        updatedList.push({
          ...it,
          rotation90: 0,
          fineAngle: 0,
          zoom: smart.zoom,
          panX: smart.panX,
          panY: smart.panY,
          smartBadge: smart.smartBadge,
        });
      }
      setItems(updatedList);
    } finally {
      setBusyMessage(null);
    }
  };

  const handleRemoveItem = (id: string) => {
    setItems((prev) => {
      const target = prev.find((x) => x.asset.id === id);
      target?.asset.dispose();
      const remaining = prev.filter((x) => x.asset.id !== id);
      if (activeId === id) {
        setActiveId(remaining[0]?.asset.id ?? null);
      }
      return remaining;
    });
  };

  const handleClearAll = () => {
    items.forEach((it) => it.asset.dispose());
    setItems([]);
    setActiveId(null);
  };

  // Pointer drag pan handlers
  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!activeItem) return;
    if ((e.target as HTMLElement).closest('button, input, select, textarea, a')) return;
    if (activeItem.presetId === 'free') {
      const edge = (e.target as HTMLElement).closest<HTMLElement>('[data-edge]')?.dataset.edge as
        | 'l' | 't' | 'r' | 'b' | 'move' | undefined;
      if (!edge) return;
      e.currentTarget.setPointerCapture(e.pointerId);
      freeDragRef.current = {
        pointerId: e.pointerId,
        edge,
        startX: e.clientX,
        startY: e.clientY,
        start: { ...(activeItem.crop ?? NO_CROP) },
      };
      return;
    }
    e.currentTarget.setPointerCapture(e.pointerId);
    dragStateRef.current = {
      pointerId: e.pointerId,
      startClientX: e.clientX,
      startClientY: e.clientY,
      startPanX: activeItem.panX,
      startPanY: activeItem.panY,
    };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const fd = freeDragRef.current;
    if (fd && fd.pointerId === e.pointerId && activeItem) {
      const box = previewCanvasRef.current?.getBoundingClientRect();
      if (!box || box.width <= 0 || box.height <= 0) return;
      const dx = (e.clientX - fd.startX) / box.width;
      const dy = (e.clientY - fd.startY) / box.height;
      const c = { ...fd.start };
      const lim = (v: number, max: number) => Math.max(0, Math.min(max, v));
      if (fd.edge === 'l') c.l = lim(fd.start.l + dx, 1 - FREE_MIN_PART - c.r);
      if (fd.edge === 'r') c.r = lim(fd.start.r - dx, 1 - FREE_MIN_PART - c.l);
      if (fd.edge === 't') c.t = lim(fd.start.t + dy, 1 - FREE_MIN_PART - c.b);
      if (fd.edge === 'b') c.b = lim(fd.start.b - dy, 1 - FREE_MIN_PART - c.t);
      if (fd.edge === 'move') {
        const mx = Math.max(-fd.start.l, Math.min(fd.start.r, dx));
        const my = Math.max(-fd.start.t, Math.min(fd.start.b, dy));
        c.l = fd.start.l + mx;
        c.r = fd.start.r - mx;
        c.t = fd.start.t + my;
        c.b = fd.start.b - my;
      }
      updateActiveItem((it) => ({ ...it, crop: c, smartBadge: 'Serbest Kırp' }));
      return;
    }
    const drag = dragStateRef.current;
    if (!drag || drag.pointerId !== e.pointerId || !activeItem) return;
    const canvas = previewCanvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dxLogical = (e.clientX - drag.startClientX) * (previewDims.width / rect.width);
    const dyLogical = (e.clientY - drag.startClientY) * (previewDims.height / rect.height);

    updateActiveItem((it) => ({
      ...it,
      panX: drag.startPanX + dxLogical,
      panY: drag.startPanY + dyLogical,
      smartBadge: 'Manuel Kadraj',
    }));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (freeDragRef.current?.pointerId === e.pointerId) freeDragRef.current = null;
    if (dragStateRef.current?.pointerId === e.pointerId) {
      dragStateRef.current = null;
    }
  };

  const handleWheelZoom = (e: React.WheelEvent<HTMLDivElement>) => {
    if (!activeItem || activeItem.presetId === 'free') return;
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.08 : -0.08;
    updateActiveItem((it) => ({
      ...it,
      zoom: Math.max(1, Math.min(4, Number((it.zoom + delta).toFixed(2)))),
      smartBadge: 'Manuel Kadraj',
    }));
  };

  const renderFullResolutionOffscreen = (item: CropItemState): HTMLCanvasElement => {
    const dims = getDimensionsForItem(item);
    const offscreen = document.createElement('canvas');
    offscreen.width = dims.width;
    offscreen.height = dims.height;
    renderCropItemToCanvas(
      offscreen,
      item,
      dims.width,
      dims.height,
      true
    );
    return offscreen;
  };

  const handleDownloadSingle = async () => {
    if (!activeItem) return;
    setBusyMessage('Tam çözünürlükte dışa aktarılıyor...');
    try {
      const dims = getDimensionsForItem(activeItem);
      const offscreen = renderFullResolutionOffscreen(activeItem);
      const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      const base = stripExtension(activeItem.asset.name);
      triggerBlobDownload(
        blob,
        `${base}_${dims.width}x${dims.height}.${ext}`
      );
    } finally {
      setBusyMessage(null);
    }
  };

  const handleDownloadBatchZip = async () => {
    if (items.length === 0) return;
    setBusyMessage(`ZIP paketi hazırlanıyor (0/${items.length})...`);
    try {
      const zip = new JSZip();
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      const usedNames = new Map<string, number>();

      for (let i = 0; i < items.length; i++) {
        setBusyMessage(`ZIP paketi hazırlanıyor (${i + 1}/${items.length})...`);
        const it = items[i];
        const dims = getDimensionsForItem(it);
        const offscreen = renderFullResolutionOffscreen(it);
        const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);

        const base = stripExtension(it.asset.name);
        const count = (usedNames.get(base) || 0) + 1;
        usedNames.set(base, count);
        const suffix = count > 1 ? `_${count}` : '';
        const filename = `${base}${suffix}_${dims.width}x${dims.height}.${ext}`;

        zip.file(filename, blob);
        // Yield briefly so UI remains responsive
        await new Promise((r) => setTimeout(r, 0));
      }

      setBusyMessage('ZIP sıkıştırılıyor...');
      const zipBlob = await zip.generateAsync({ type: 'blob' });
      const mixed = new Set(items.map((it) => `${getDimensionsForItem(it).width}x${getDimensionsForItem(it).height}`)).size > 1;
      const zipTag = mixed
        ? 'karisik-boyut'
        : presetId === 'original'
          ? 'orijinal-boyut'
          : `${targetDimensions.width}x${targetDimensions.height}`;
      triggerBlobDownload(zipBlob, `bilkod-studio-${zipTag}-paket.zip`);
    } finally {
      setBusyMessage(null);
    }
  };

  const handleDownloadBatchSeparate = async () => {
    if (items.length === 0) return;
    setBusyMessage(`Dosyalar ayrı ayrı indiriliyor (0/${items.length})...`);
    try {
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      const usedNames = new Map<string, number>();

      for (let i = 0; i < items.length; i++) {
        setBusyMessage(`Dosyalar ayrı ayrı indiriliyor (${i + 1}/${items.length})...`);
        const it = items[i];
        const dims = getDimensionsForItem(it);
        const offscreen = renderFullResolutionOffscreen(it);
        const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);

        const base = stripExtension(it.asset.name);
        const count = (usedNames.get(base) || 0) + 1;
        usedNames.set(base, count);
        const suffix = count > 1 ? `_${count}` : '';
        triggerBlobDownload(blob, `${base}${suffix}_${dims.width}x${dims.height}.${ext}`);

        await new Promise((r) => setTimeout(r, 140));
      }
    } finally {
      setBusyMessage(null);
    }
  };

  /**
   * For Netleştir: the same crop, but at the photo's real resolution when the format would stretch it. Stretched
   * pixels are only a blurry guess; the AI makes a far better (and faster) job of enlarging the real ones. The
   * post size travels along and the result is brought to it at the end.
   */
  const renderForEnhance = async (item: CropItemState): Promise<File> => {
    const dims = getDimensionsForItem(item);
    const { scale } = computeCoverGeometry(
      item.asset.width,
      item.asset.height,
      dims.width,
      dims.height,
      item.rotation90,
      item.fineAngle,
      item.zoom
    );
    let offscreen: HTMLCanvasElement;
    if (item.presetId !== 'free' && scale > 1.05) {
      offscreen = document.createElement('canvas');
      offscreen.width = Math.max(16, Math.round(dims.width / scale));
      offscreen.height = Math.max(16, Math.round(dims.height / scale));
      renderCropItemToCanvas(offscreen, item, dims.width, dims.height, true);
    } else {
      offscreen = renderFullResolutionOffscreen(item);
    }
    const file = await canvasToFile(offscreen, `${stripExtension(item.asset.name)}_${dims.width}x${dims.height}`, 'png', 96);
    if (item.presetId !== 'free' && scale > 1.05) setTargetSize(file, dims.width, dims.height);
    return file;
  };

  /** "Kırp" in Serbest Kırp: the photo becomes only the kept part (then any format can be chosen for it). */
  const handleApplyFreeCrop = async () => {
    const item = activeItem;
    if (!item || item.presetId !== 'free') return;
    setBusyMessage('Kırpılıyor...');
    try {
      const offscreen = renderFullResolutionOffscreen(item);
      const named = await canvasToFile(offscreen, `${stripExtension(item.asset.name)}_kirpik`, 'png', 96);
      const asset = await loadImageAsset(named);
      const oldAsset = item.asset;
      setItems((prev) =>
        prev.map((it) =>
          it.asset.id === oldAsset.id
            ? {
                ...it,
                asset,
                crop: { ...NO_CROP },
                rotation90: 0,
                fineAngle: 0,
                zoom: 1,
                panX: 0,
                panY: 0,
                brightness: 0, // already baked into the cropped pixels
                contrast: 0,
                saturation: 0,
                smartBadge: `Kırpıldı (${asset.width}×${asset.height})`,
              }
            : it
        )
      );
      setActiveId(asset.id);
      oldAsset.dispose();
    } finally {
      setBusyMessage(null);
    }
  };

  const handleTransferActive = async (targetModule: ModuleId) => {
    if (!activeItem) return;
    setBusyMessage('Görsel diğer modüle aktarılıyor...');
    try {
      if (targetModule === 'enhance') {
        onTransferToModule(targetModule, await renderForEnhance(activeItem));
        return;
      }
      const offscreen = renderFullResolutionOffscreen(activeItem);
      const base = `${stripExtension(activeItem.asset.name)}_${targetDimensions.width}x${targetDimensions.height}`;
      const file = await canvasToFile(offscreen, base, 'png', 96);
      onTransferToModule(targetModule, file);
    } finally {
      setBusyMessage(null);
    }
  };

  const handleTransferAll = async (targetModule: ModuleId) => {
    if (items.length === 0) return;
    setBusyMessage(`Tüm fotoğraflar diğer modüle aktarılıyor (0/${items.length})...`);
    try {
      const files: File[] = [];
      for (let i = 0; i < items.length; i++) {
        setBusyMessage(`Tüm fotoğraflar diğer modüle aktarılıyor (${i + 1}/${items.length})...`);
        const it = items[i];
        if (targetModule === 'enhance') {
          files.push(await renderForEnhance(it));
          continue;
        }
        const dims = getDimensionsForItem(it);
        const offscreen = renderFullResolutionOffscreen(it);
        const base = `${stripExtension(it.asset.name)}_${dims.width}x${dims.height}`;
        const file = await canvasToFile(offscreen, base, 'png', 96);
        files.push(file);
      }
      onTransferToModule(targetModule, files);
    } finally {
      setBusyMessage(null);
    }
  };

  return (
    <div
      className="h-full w-full flex flex-col lg:flex-row overflow-hidden relative"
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
        const dropped = Array.from(e.dataTransfer.files || []);
        if (dropped.length > 0) void addFiles(dropped);
      }}
    >
      {/* Left/Center Main Canvas + Filmstrip */}
      <div className="flex-1 min-w-0 min-h-[320px] lg:min-h-0 flex flex-col bg-zinc-950">
        {/* Top Workspace Info Bar */}
        <div className="h-11 px-4 border-b border-zinc-800/80 flex items-center justify-between gap-2 text-xs bg-zinc-900/40 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <span className="font-medium text-zinc-200">Hedef Çıktı:</span>
            <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 font-mono text-[11px]">
              {targetDimensions.width} × {targetDimensions.height} px
            </span>
            {activeItem && (
              <span className="text-zinc-500 hidden sm:inline truncate">
                • Kaynak: {activeItem.asset.width}×{activeItem.asset.height}px ({activeItem.asset.name})
              </span>
            )}
            {activeItem?.smartBadge && (
              <span className="px-2 py-0.5 rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/20 text-[11px] hidden md:inline">
                {activeItem.smartBadge}
              </span>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            {items.length > 1 && (
              <button
                type="button"
                onClick={() => setViewMode((m) => (m === 'grid' ? 'single' : 'grid'))}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11px] font-medium transition bg-indigo-500/15 text-indigo-200 border-indigo-500/30 hover:bg-indigo-500/25"
              >
                {viewMode === 'grid' ? (
                  <>
                    <Maximize2 className="w-3.5 h-3.5" />
                    Tekli Görünüm
                  </>
                ) : (
                  <>
                    <LayoutGrid className="w-3.5 h-3.5" />
                    Toplu Görünüm ({items.length} Fotoğraf)
                  </>
                )}
              </button>
            )}

            <button
              type="button"
              onClick={() => setShowGrid((g) => !g)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11px] font-medium transition ${
                showGrid
                  ? 'bg-zinc-800 text-zinc-100 border-zinc-700'
                  : 'bg-zinc-900 text-zinc-400 border-zinc-800 hover:text-zinc-200'
              }`}
            >
              <Grid3X3 className="w-3.5 h-3.5" />
              3×3 Izgara
            </button>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium transition"
            >
              <Plus className="w-3.5 h-3.5" />
              Fotoğraf Ekle
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept={IMAGE_ACCEPT_ATTR}
              multiple
              className="hidden"
              onChange={(e) => {
                const files = Array.from(e.target.files || []);
                e.target.value = '';
                if (files.length > 0) void addFiles(files);
              }}
            />
          </div>
        </div>

        {/* Center Interactive Crop Stage */}
        <div
          className={`flex-1 min-h-0 bg-checkerboard relative overflow-hidden ${
            viewMode === 'grid' && items.length > 0
              ? 'overflow-y-auto p-4 sm:p-6'
              : 'flex items-center justify-center p-4 sm:p-6'
          }`}
        >
          {viewMode === 'grid' && items.length > 0 ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-4">
              {items.map((it, idx) => (
                <BatchCropCard
                  key={it.asset.id}
                  item={it}
                  index={idx}
                  targetWidth={getDimensionsForItem(it).width}
                  targetHeight={getDimensionsForItem(it).height}
                  isActive={activeItem?.asset.id === it.asset.id}
                  onSelect={() => setActiveId(it.asset.id)}
                  onEnlarge={() => {
                    setActiveId(it.asset.id);
                    setViewMode('single');
                  }}
                  onRemove={() => handleRemoveItem(it.asset.id)}
                  onUpdate={(updater) => updateItemById(it.asset.id, updater)}
                />
              ))}
            </div>
          ) : !activeItem ? (
            <div
              onClick={() => fileInputRef.current?.click()}
              className={`max-w-lg w-full rounded-2xl border-2 border-dashed p-10 text-center cursor-pointer transition-all ${
                isDraggingOver
                  ? 'border-indigo-400 bg-indigo-500/10'
                  : 'border-zinc-800 bg-zinc-900/80 hover:border-zinc-700 hover:bg-zinc-900'
              }`}
            >
              <div className="w-12 h-12 rounded-2xl bg-indigo-500/15 border border-indigo-500/30 flex items-center justify-center mx-auto mb-4">
                <Upload className="w-6 h-6 text-indigo-400" />
              </div>
              <h2 className="text-base font-semibold text-zinc-100 mb-1">
                Tekli veya Çoklu Fotoğraf Yükleyin (HEIC Destekli)
              </h2>
              <p className="text-xs text-zinc-400 leading-relaxed mb-4">
                JPG, PNG, WEBP veya iPhone <strong>.HEIC / .HEIF</strong> fotoğrafları sürükleyip bırakın.
                İster kırpıp boyutlandırın, ister <strong>Orijinal Boyut</strong> ile doğrudan JPG/PNG'ye dönüştürün.
              </p>
              <span className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium shadow-sm">
                <Upload className="w-3.5 h-3.5" />
                Bilgisayardan Fotoğraf Seç
              </span>
            </div>
          ) : (
            <div
              className="relative flex items-center justify-center max-w-full max-h-full cursor-grab active:cursor-grabbing touch-none shadow-2xl shadow-black/70 ring-1 ring-zinc-700/80"
              style={{
                aspectRatio: `${previewDims.width} / ${previewDims.height}`,
                height:
                  previewDims.height >= previewDims.width ? '100%' : 'auto',
                width:
                  previewDims.width > previewDims.height ? '100%' : 'auto',
                maxHeight: '100%',
                maxWidth: '100%',
              }}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
              onWheel={handleWheelZoom}
            >
              <canvas
                ref={previewCanvasRef}
                className="w-full h-full block object-contain pointer-events-none"
              />

              {isFree && activeItem && (() => {
                const c = activeItem.crop ?? NO_CROP;
                const pct = (v: number) => `${(v * 100).toFixed(3)}%`;
                const r = freeCropRect(activeItem);
                const handle = 'absolute bg-white rounded-full shadow ring-1 ring-black/40';
                return (
                  <div className="absolute inset-0">
                    {/* darkened cut-off parts */}
                    <div className="absolute inset-x-0 top-0 bg-black/60 pointer-events-none" style={{ height: pct(c.t) }} />
                    <div className="absolute inset-x-0 bottom-0 bg-black/60 pointer-events-none" style={{ height: pct(c.b) }} />
                    <div className="absolute left-0 bg-black/60 pointer-events-none" style={{ top: pct(c.t), bottom: pct(c.b), width: pct(c.l) }} />
                    <div className="absolute right-0 bg-black/60 pointer-events-none" style={{ top: pct(c.t), bottom: pct(c.b), width: pct(c.r) }} />
                    <div
                      data-edge="move"
                      className="absolute border-2 border-white/90 cursor-move"
                      style={{ left: pct(c.l), right: pct(c.r), top: pct(c.t), bottom: pct(c.b) }}
                    >
                      <div data-edge="t" className="absolute -top-3 left-4 right-4 h-6 cursor-ns-resize flex items-center justify-center"><div className={`${handle} w-10 h-1.5`} /></div>
                      <div data-edge="b" className="absolute -bottom-3 left-4 right-4 h-6 cursor-ns-resize flex items-center justify-center"><div className={`${handle} w-10 h-1.5`} /></div>
                      <div data-edge="l" className="absolute -left-3 top-4 bottom-4 w-6 cursor-ew-resize flex items-center justify-center"><div className={`${handle} w-1.5 h-10`} /></div>
                      <div data-edge="r" className="absolute -right-3 top-4 bottom-4 w-6 cursor-ew-resize flex items-center justify-center"><div className={`${handle} w-1.5 h-10`} /></div>
                      <div className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-black/70 text-[10px] text-zinc-200 pointer-events-none">
                        {r.w}×{r.h}
                      </div>
                      {(c.l > 0 || c.t > 0 || c.r > 0 || c.b > 0) && (
                        <button
                          type="button"
                          onClick={() => void handleApplyFreeCrop()}
                          className="absolute top-1 right-1 px-2.5 py-1 rounded-md bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold shadow"
                        >
                          ✓ Kırp
                        </button>
                      )}
                    </div>
                  </div>
                );
              })()}

              {/* Pure DOM 3x3 Rule-of-Thirds Overlay (Never exported!) */}
              {showGrid && (
                <div className="absolute inset-0 pointer-events-none">
                  <div className="absolute left-1/3 top-0 bottom-0 w-px bg-white/35 shadow-[0_0_2px_rgba(0,0,0,0.6)]" />
                  <div className="absolute left-2/3 top-0 bottom-0 w-px bg-white/35 shadow-[0_0_2px_rgba(0,0,0,0.6)]" />
                  <div className="absolute top-1/3 left-0 right-0 h-px bg-white/35 shadow-[0_0_2px_rgba(0,0,0,0.6)]" />
                  <div className="absolute top-2/3 left-0 right-0 h-px bg-white/35 shadow-[0_0_2px_rgba(0,0,0,0.6)]" />
                </div>
              )}

              <div className="absolute bottom-2.5 left-1/2 -translate-x-1/2 px-2.5 py-1 rounded-full bg-zinc-950/80 backdrop-blur border border-zinc-800/90 text-[11px] text-zinc-300 pointer-events-none whitespace-nowrap">
                {isFree
                  ? 'Kenarları sürükle • İçinden tutup kaydır • Bitince çerçevedeki "✓ Kırp"a bas'
                  : <>Sürükle/tekerlek ile kadrajla • Ok tuşları hassas kaydırır (Shift = 10px) • R döndürür ({activeItem.zoom.toFixed(2)}x)</>}
              </div>
            </div>
          )}

          {busyMessage && (
            <div className="absolute top-4 left-1/2 -translate-x-1/2 px-3.5 py-2 rounded-xl bg-zinc-900/95 border border-indigo-500/40 text-xs text-indigo-200 shadow-lg flex items-center gap-2 z-20">
              <RefreshCcw className="w-3.5 h-3.5 animate-spin text-indigo-400" />
              <span>{busyMessage}</span>
            </div>
          )}
        </div>

        {/* Multi-Photo Filmstrip */}
        {items.length > 0 && (
          <div className="h-28 shrink-0 border-t border-zinc-800/90 bg-zinc-900/80 px-4 py-2 flex flex-col justify-between">
            <div className="flex items-center justify-between text-[11px] text-zinc-400">
              <span>
                Yüklü Fotoğraflar ({items.length}) — Her fotoğrafa tıklayarak ayrı kadraj yapabilirsiniz
              </span>
              <button
                type="button"
                onClick={handleClearAll}
                className="text-zinc-400 hover:text-rose-400 inline-flex items-center gap-1 transition"
              >
                <Trash2 className="w-3 h-3" />
                Tümünü Temizle
              </button>
            </div>

            <div className="flex items-center gap-2.5 overflow-x-auto pb-1">
              {items.map((it, idx) => {
                const selected = activeItem?.asset.id === it.asset.id;
                return (
                  <div
                    key={it.asset.id}
                    onClick={() => setActiveId(it.asset.id)}
                    className={`group relative w-16 h-16 rounded-lg overflow-hidden shrink-0 cursor-pointer border-2 transition ${
                      selected
                        ? 'border-indigo-500 ring-2 ring-indigo-500/30'
                        : 'border-zinc-800 hover:border-zinc-600'
                    }`}
                  >
                    <img
                      src={it.asset.previewUrl}
                      alt={it.asset.name}
                      className="w-full h-full object-cover"
                    />
                    <span className="absolute bottom-0.5 left-1 px-1 rounded bg-black/70 text-[9px] text-zinc-200">
                      #{idx + 1}
                    </span>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleRemoveItem(it.asset.id);
                      }}
                      title="Fotoğrafı Kaldır"
                      className="absolute top-0.5 right-0.5 w-4 h-4 rounded bg-black/75 text-zinc-300 hover:text-rose-400 flex items-center justify-center opacity-0 group-hover:opacity-100 transition"
                    >
                      ×
                    </button>
                  </div>
                );
              })}

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="w-16 h-16 rounded-lg border border-dashed border-zinc-700 hover:border-indigo-500 bg-zinc-950/60 hover:bg-zinc-900 flex flex-col items-center justify-center gap-1 text-[10px] text-zinc-400 hover:text-indigo-300 shrink-0 transition"
              >
                <Plus className="w-4 h-4" />
                <span>Ekle</span>
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Right Control Sidebar */}
      <aside className="w-full lg:w-[340px] xl:w-96 max-h-[46vh] lg:max-h-none shrink-0 border-t lg:border-t-0 lg:border-l border-zinc-800/90 bg-zinc-900/95 overflow-y-auto p-4 space-y-5">
        {/* 1. Target Aspect Ratio / Custom Size */}
        <section className="space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              1. Format & Hedef Çözünürlük
            </h3>
            <button
              type="button"
              disabled={!activeItem || Boolean(busyMessage)}
              onClick={() => void handleResetAll()}
              title={
                applyToAll
                  ? 'Tüm fotoğrafları 4:5 formata, döndürmesiz ve renk ayarsız hâle sıfırla'
                  : 'Seçili fotoğrafı 4:5 formata, döndürmesiz ve renk ayarsız hâle sıfırla'
              }
              className="px-2 py-1 rounded-lg bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 border border-zinc-700 text-[11px] font-medium text-zinc-200 transition"
            >
              Sıfırla
            </button>
          </div>
          <p className="text-[10px] text-zinc-500 leading-snug">
            {applyToAll
              ? 'Format tüm fotoğraflara uygulanır ("Tüm Fotoğraflara Uygula" açık).'
              : 'Format yalnızca seçili fotoğrafa uygulanır; her fotoğraf kendi boyutunu korur.'}
          </p>
          <div className="grid grid-cols-2 gap-2">
            {CROP_PRESETS.map((preset) => {
              const active = presetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => void handlePresetChange(preset.id)}
                  className={`p-2.5 rounded-xl border text-left transition ${
                    active
                      ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100'
                      : 'bg-zinc-950/70 border-zinc-800 text-zinc-300 hover:border-zinc-700'
                  }`}
                >
                  <div className="text-xs font-semibold">{preset.label}</div>
                  <div className="text-[11px] text-zinc-400">{preset.subLabel}</div>
                </button>
              );
            })}
          </div>

          {presetId === 'custom' && (
            <div className="grid grid-cols-2 gap-2 pt-1">
              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">
                  Genişlik (px)
                </label>
                <input
                  type="number"
                  min={64}
                  max={8192}
                  value={customWidth}
                  onChange={(e) => handleCustomSizeChange('w', Number(e.target.value))}
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-2.5 py-1.5 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
                />
              </div>
              <div>
                <label className="block text-[11px] text-zinc-400 mb-1">
                  Yükseklik (px)
                </label>
                <input
                  type="number"
                  min={64}
                  max={8192}
                  value={customHeight}
                  onChange={(e) => handleCustomSizeChange('h', Number(e.target.value))}
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-2.5 py-1.5 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
                />
              </div>
            </div>
          )}
        </section>

        {/* 2. Automatic Smart Crop */}
        <section className="space-y-2 pt-2 border-t border-zinc-800/80">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            2. Akıllı Otomatik Kırpma
          </h3>
          <div className="grid grid-cols-1 gap-2">
            <button
              type="button"
              disabled={!activeItem || Boolean(busyMessage)}
              onClick={handleAutoCropActive}
              className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-xs font-medium text-zinc-100 border border-zinc-700 transition"
            >
              <Focus className="w-3.5 h-3.5 text-indigo-400" />
              Otomatik Odakla (Aktif Fotoğraf)
            </button>

            {items.length > 1 && (
              <button
                type="button"
                disabled={Boolean(busyMessage)}
                onClick={handleAutoCropAll}
                className="w-full flex items-center justify-center gap-2 px-3 py-2 rounded-xl bg-indigo-500/15 hover:bg-indigo-500/25 disabled:opacity-40 text-xs font-medium text-indigo-200 border border-indigo-500/30 transition"
              >
                <Sparkles className="w-3.5 h-3.5 text-indigo-400" />
                Tüm Fotoğraflara Otomatik Uygula ({items.length})
              </button>
            )}
          </div>
        </section>

        {/* 3. Manual Zoom & Rotation */}
        <section className="space-y-3 pt-2 border-t border-zinc-800/80">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              3. Manuel Kadraj & Döndürme
            </h3>
            <button
              type="button"
              disabled={!activeItem}
              onClick={() =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  zoom: 1,
                  panX: 0,
                  panY: 0,
                  rotation90: 0,
                  fineAngle: 0,
                  smartBadge: 'Sıfırlandı',
                }))
              }
              className="text-[11px] text-zinc-400 hover:text-zinc-200 disabled:opacity-40"
            >
              Kadrajı Sıfırla
            </button>
          </div>

          {items.length > 1 && (
            <div className="flex items-center justify-between gap-2 px-2.5 py-2 rounded-lg bg-zinc-950/70 border border-zinc-800">
              <button
                type="button"
                onClick={() => setApplyToAll((v) => !v)}
                className="flex items-center gap-2 text-xs text-zinc-200"
              >
                <span
                  className={`inline-flex items-center w-8 h-4 rounded-full px-0.5 transition ${
                    applyToAll ? 'bg-indigo-600 justify-end' : 'bg-zinc-700 justify-start'
                  }`}
                >
                  <span className="w-3 h-3 rounded-full bg-white block" />
                </span>
                İşlemleri Tüm Fotoğraflara Uygula
              </button>
              <button
                type="button"
                disabled={!activeItem}
                onClick={handleCopyActiveToAll}
                title="Aktif Ayarları Tümüne Kopyala"
                className="inline-flex items-center gap-1 text-[11px] text-indigo-300 hover:text-indigo-200 disabled:opacity-40 shrink-0"
              >
                <Copy className="w-3 h-3" />
                Tümüne Kopyala
              </button>
            </div>
          )}

          <p className="text-[10px] text-zinc-500 -mt-1">
            İpucu: Odaktaki fotoğrafta ok tuşları ile kaydır (Shift = 10px), R ile döndür, kaydırıcılara çift tıklayarak sıfırla.
          </p>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-300 flex items-center gap-1.5">
                <ZoomIn className="w-3.5 h-3.5 text-zinc-400" />
                Yakınlaştırma (Zoom)
              </span>
              <span className="font-mono text-[11px] text-zinc-400">
                {activeItem ? `${activeItem.zoom.toFixed(2)}x` : '1.00x'}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={4}
              step={0.02}
              disabled={!activeItem}
              value={activeItem?.zoom ?? 1}
              onChange={(e) =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  zoom: Number(e.target.value),
                  smartBadge: 'Manuel Kadraj',
                }))
              }
              onDoubleClick={() =>
                applyUpdateToTargets((it) => ({ ...it, zoom: 1, smartBadge: 'Zoom Sıfırlandı' }))
              }
              title="Çift tıklayarak sıfırla (1.00x)"
              className="w-full"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-300">Hassas Açı Düzeltme</span>
              <span className="font-mono text-[11px] text-zinc-400">
                {activeItem ? `${activeItem.fineAngle.toFixed(1)}°` : '0.0°'}
              </span>
            </div>
            <input
              type="range"
              min={-45}
              max={45}
              step={0.5}
              disabled={!activeItem}
              value={activeItem?.fineAngle ?? 0}
              onChange={(e) =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  fineAngle: Number(e.target.value),
                  smartBadge: 'Manuel Kadraj',
                }))
              }
              onDoubleClick={() =>
                applyUpdateToTargets((it) => ({ ...it, fineAngle: 0, smartBadge: 'Açı Sıfırlandı' }))
              }
              title="Çift tıklayarak sıfırla (0.0°)"
              className="w-full"
            />
          </div>

          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              disabled={!activeItem}
              onClick={() =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  rotation90: (it.rotation90 - 90 + 360) % 360,
                  smartBadge: 'Manuel Kadraj',
                }))
              }
              title="90° Sola Döndür (Shift+R)"
              className="flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 hover:border-zinc-700 disabled:opacity-40 text-xs text-zinc-200 transition"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              90° Sola
            </button>
            <button
              type="button"
              disabled={!activeItem}
              onClick={() =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  rotation90: (it.rotation90 + 90) % 360,
                  smartBadge: 'Manuel Kadraj',
                }))
              }
              title="90° Sağa Döndür (R)"
              className="flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-zinc-950 border border-zinc-800 hover:border-zinc-700 disabled:opacity-40 text-xs text-zinc-200 transition"
            >
              <RotateCw className="w-3.5 h-3.5" />
              90° Sağa
            </button>
          </div>
        </section>

        {/* 4. Quick Light & Color */}
        <section className="space-y-3 pt-2 border-t border-zinc-800/80">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            4. Hızlı Işık & Renk
          </h3>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-300">Parlaklık</span>
              <span className="font-mono text-[11px] text-zinc-400">
                {activeItem ? activeItem.brightness : 0}
              </span>
            </div>
            <input
              type="range"
              min={-100}
              max={100}
              step={1}
              disabled={!activeItem}
              value={activeItem?.brightness ?? 0}
              onChange={(e) =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  brightness: Number(e.target.value),
                }))
              }
              onDoubleClick={() => applyUpdateToTargets((it) => ({ ...it, brightness: 0 }))}
              title="Çift tıklayarak sıfırla"
              className="w-full"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-300">Kontrast</span>
              <span className="font-mono text-[11px] text-zinc-400">
                {activeItem ? activeItem.contrast : 0}
              </span>
            </div>
            <input
              type="range"
              min={-100}
              max={100}
              step={1}
              disabled={!activeItem}
              value={activeItem?.contrast ?? 0}
              onChange={(e) =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  contrast: Number(e.target.value),
                }))
              }
              onDoubleClick={() => applyUpdateToTargets((it) => ({ ...it, contrast: 0 }))}
              title="Çift tıklayarak sıfırla"
              className="w-full"
            />
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-xs">
              <span className="text-zinc-300">Doygunluk</span>
              <span className="font-mono text-[11px] text-zinc-400">
                {activeItem ? activeItem.saturation : 0}
              </span>
            </div>
            <input
              type="range"
              min={-100}
              max={100}
              step={1}
              disabled={!activeItem}
              value={activeItem?.saturation ?? 0}
              onChange={(e) =>
                applyUpdateToTargets((it) => ({
                  ...it,
                  saturation: Number(e.target.value),
                }))
              }
              onDoubleClick={() => applyUpdateToTargets((it) => ({ ...it, saturation: 0 }))}
              title="Çift tıklayarak sıfırla"
              className="w-full"
            />
          </div>
        </section>

        {/* 5. Export Format & Download */}
        <section className="space-y-3 pt-2 border-t border-zinc-800/80">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
            5. Çıktı Formatı & İndirme
          </h3>

          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={() => setExportFormat('jpeg')}
              className={`py-1.5 px-3 rounded-lg border text-xs font-medium transition ${
                exportFormat === 'jpeg'
                  ? 'bg-indigo-600/20 border-indigo-500 text-indigo-200'
                  : 'bg-zinc-950 border-zinc-800 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              JPG (Sosyal Medya)
            </button>
            <button
              type="button"
              onClick={() => setExportFormat('png')}
              className={`py-1.5 px-3 rounded-lg border text-xs font-medium transition ${
                exportFormat === 'png'
                  ? 'bg-indigo-600/20 border-indigo-500 text-indigo-200'
                  : 'bg-zinc-950 border-zinc-800 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              PNG (Kayıpsız)
            </button>
          </div>

          {exportFormat === 'jpeg' && (
            <div className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="text-zinc-400">JPG Kalitesi</span>
                <span className="font-mono text-zinc-300">%{jpegQuality}</span>
              </div>
              <input
                type="range"
                min={60}
                max={100}
                step={1}
                value={jpegQuality}
                onChange={(e) => setJpegQuality(Number(e.target.value))}
                className="w-full"
              />
            </div>
          )}

          <div className="space-y-2 pt-1">
            <button
              type="button"
              disabled={!activeItem || Boolean(busyMessage)}
              onClick={handleDownloadSingle}
              className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm shadow-indigo-600/25 transition"
            >
              <Download className="w-4 h-4" />
              Aktif Fotoğrafı İndir ({targetDimensions.width}×{targetDimensions.height})
            </button>

            {items.length > 1 && (
              <div className="grid grid-cols-2 gap-2">
                <button
                  type="button"
                  disabled={Boolean(busyMessage)}
                  onClick={handleDownloadBatchZip}
                  className="flex items-center justify-center gap-1.5 py-2.5 px-3 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm transition"
                >
                  <FolderArchive className="w-4 h-4" />
                  ZIP ({items.length})
                </button>
                <button
                  type="button"
                  disabled={Boolean(busyMessage)}
                  onClick={handleDownloadBatchSeparate}
                  className="flex items-center justify-center gap-1.5 py-2.5 px-3 rounded-xl bg-zinc-800 hover:bg-zinc-700 disabled:opacity-40 text-zinc-100 text-xs font-semibold border border-zinc-700 shadow-sm transition"
                >
                  <Files className="w-4 h-4" />
                  Ayrı Ayrı İndir
                </button>
              </div>
            )}
          </div>
        </section>

        {/* 5. Quick Handoff to Other Studio Modules */}
        {activeItem && (
          <section className="space-y-2 pt-2 border-t border-zinc-800/80">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
              Diğer Modüle Aktar
            </h3>
            <div className="grid grid-cols-1 gap-1.5">
              <button
                type="button"
                onClick={() => handleTransferActive('enhance')}
                className="flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
              >
                <span>AI Kalite Artırmaya Aktar</span>
                <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
              </button>
              <button
                type="button"
                onClick={() => handleTransferActive('post')}
                className="flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
              >
                <span>Post Editörüne Aktar</span>
                <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
              </button>
              <button
                type="button"
                onClick={() => handleTransferActive('story')}
                className="flex items-center justify-between px-3 py-2 rounded-lg bg-zinc-950 hover:bg-zinc-800 border border-zinc-800 text-xs text-zinc-200 transition"
              >
                <span>Story Stüdyosuna Aktar</span>
                <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
              </button>

              {items.length > 1 && (
                <>
                  <button
                    type="button"
                    disabled={Boolean(busyMessage)}
                    onClick={() => void handleTransferAll('enhance')}
                    className="flex items-center justify-between px-3 py-2 rounded-lg bg-indigo-500/15 hover:bg-indigo-500/25 disabled:opacity-40 border border-indigo-500/30 text-xs text-indigo-200 transition"
                  >
                    <span>Tümünü AI Kaliteye Aktar ({items.length})</span>
                    <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
                  </button>
                  <button
                    type="button"
                    disabled={Boolean(busyMessage)}
                    onClick={() => void handleTransferAll('post')}
                    className="flex items-center justify-between px-3 py-2 rounded-lg bg-indigo-500/15 hover:bg-indigo-500/25 disabled:opacity-40 border border-indigo-500/30 text-xs text-indigo-200 transition"
                  >
                    <span>Tümünü Post Editörüne Aktar ({items.length})</span>
                    <ArrowRight className="w-3.5 h-3.5 text-indigo-400" />
                  </button>
                </>
              )}
            </div>
          </section>
        )}
      </aside>
    </div>
  );
};
