import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Upload,
  Plus,
  Copy,
  Trash2,
  AlignLeft,
  AlignCenter,
  AlignRight,
  Download,
  RotateCcw,
  Sliders,
  Type,
  Keyboard,
  ArrowRight,
  ZoomIn,
} from 'lucide-react';
import {
  ColorAdjustments,
  DEFAULT_COLOR_ADJUSTMENTS,
  ExportFormat,
  FontWeightValue,
  ModuleId,
  TextLayer,
  TransferredAsset,
} from '../types/studio';
import { BUILTIN_FONTS, ensureFontReadyForCanvas } from '../utils/fontStore';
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
  drawTextLayer,
  ensureLayersFontsLoaded,
  measureTextLayerBounds,
  prepareHighQualitySource,
  renderAdjustedBackdrop,
  triggerBlobDownload,
} from '../utils/canvasExport';
import { FontManagerControl } from '../components/FontManagerControl';
import JSZip from 'jszip';

interface PostRatioOption {
  id: string;
  label: string;
  width: number;
  height: number;
}

const POST_RATIOS: PostRatioOption[] = [
  { id: '4:5', label: '4:5 Dikey (1080×1350)', width: 1080, height: 1350 },
  { id: '3:4', label: '3:4 Portre (1080×1440)', width: 1080, height: 1440 },
  { id: '1:1', label: '1:1 Kare (1080×1080)', width: 1080, height: 1080 },
  { id: '4:3', label: '4:3 Yatay (1440×1080)', width: 1440, height: 1080 },
];

const QUICK_COLORS = [
  '#FFFFFF',
  '#F4F4F5',
  '#09090B',
  '#FACC15',
  '#F97316',
  '#EF4444',
  '#EC4899',
  '#6366F1',
  '#10B981',
  '#38BDF8',
];

const WEIGHT_OPTIONS: { value: FontWeightValue; label: string }[] = [
  { value: 400, label: 'Normal (400)' },
  { value: 500, label: 'Medium (500)' },
  { value: 600, label: 'SemiBold (600)' },
  { value: 700, label: 'Bold (700)' },
  { value: 800, label: 'ExtraBold (800)' },
  { value: 900, label: 'Black (900)' },
];

const ARROW_KEYS = new Set(['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown']);

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  if (tag === 'INPUT') {
    const type = (target as HTMLInputElement).type;
    // Checkbox / color / file / button inputs don't consume arrows or Delete.
    return !['checkbox', 'color', 'file', 'button', 'submit', 'reset'].includes(type);
  }
  return tag === 'TEXTAREA' || tag === 'SELECT' || target.isContentEditable;
}

/** Defaults used by the double-click slider reset of a text layer. */
const LAYER_RESET_DEFAULTS = {
  fontSize: 64,
  lineHeight: 1.2,
  strokeWidth: 3,
  shadowBlur: 14,
  shadowOffsetX: 0,
  shadowOffsetY: 4,
  bgOpacity: 0.65,
} as const;

function createDefaultTextLayer(canvasW: number, canvasH: number, index: number): TextLayer {
  return {
    id: `txt_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    text: index === 1 ? 'Yeni Paylaşım Başlığı' : `Metin Katmanı ${index}`,
    x: Math.round(canvasW / 2),
    y: Math.round(canvasH * 0.78),
    maxWidth: Math.round(canvasW * 0.84),
    fontFamily: BUILTIN_FONTS[0].familyExpr,
    fontSize: 64,
    fontWeight: 700,
    align: 'center',
    lineHeight: 1.2,
    color: '#FFFFFF',
    strokeWidth: 3,
    strokeColor: '#09090B',
    shadowColor: 'rgba(0,0,0,0.65)',
    shadowBlur: 14,
    shadowOffsetX: 0,
    shadowOffsetY: 4,
    bgEnabled: false,
    bgColor: '#09090B',
    bgOpacity: 0.65,
    bgPadding: 22,
    bgRadius: 18,
  };
}

interface PostSlide {
  id: string;
  photoAsset: LoadedImageAsset | null;
  bgZoom: number;
  bgPanX: number;
  bgPanY: number;
  adjustments: ColorAdjustments;
  layers: TextLayer[];
}

function createEmptySlide(): PostSlide {
  return {
    id: `slide_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
    photoAsset: null,
    bgZoom: 1,
    bgPanX: 0,
    bgPanY: 0,
    adjustments: DEFAULT_COLOR_ADJUSTMENTS,
    layers: [],
  };
}

interface PostEditorModuleProps {
  incomingAsset: TransferredAsset | null;
  onConsumeIncoming: () => void;
  onTransferToModule: (target: ModuleId, fileOrFiles: File | File[]) => void;
}

export const PostEditorModule: React.FC<PostEditorModuleProps> = ({
  incomingAsset,
  onConsumeIncoming,
  onTransferToModule,
}) => {
  const [slides, setSlides] = useState<PostSlide[]>(() => [createEmptySlide()]);
  const [activeSlideId, setActiveSlideId] = useState<string>(() => slides[0].id);
  const [ratioId, setRatioId] = useState<string>('4:5');

  const activeSlide = slides.find((s) => s.id === activeSlideId) ?? slides[0];
  const photoAsset = activeSlide.photoAsset;
  const bgZoom = activeSlide.bgZoom;
  const bgPanX = activeSlide.bgPanX;
  const bgPanY = activeSlide.bgPanY;
  const adjustments = activeSlide.adjustments;
  const layers = activeSlide.layers;

  const updateActiveSlide = useCallback(
    (patch: Partial<PostSlide> | ((s: PostSlide) => Partial<PostSlide>)) => {
      setSlides((prev) =>
        prev.map((s) =>
          s.id === activeSlideId ? { ...s, ...(typeof patch === 'function' ? patch(s) : patch) } : s
        )
      );
    },
    [activeSlideId]
  );

  const [selectedLayerId, setSelectedLayerId] = useState<string | null>(null);
  const [activePanelTab, setActivePanelTab] = useState<'text' | 'color'>('text');

  const [snapGuideX, setSnapGuideX] = useState<boolean>(false);
  const [snapGuideY, setSnapGuideY] = useState<boolean>(false);
  const [fontTick, setFontTick] = useState<number>(0);
  const handleFontsUpdated = useCallback(() => setFontTick((t) => t + 1), []);

  const [exportFormat, setExportFormat] = useState<ExportFormat>('jpeg');
  const [jpegQuality, setJpegQuality] = useState<number>(94);
  const [isExporting, setIsExporting] = useState<boolean>(false);
  const [isDraggingOver, setIsDraggingOver] = useState<boolean>(false);

  const rootRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const addSlideFileInputRef = useRef<HTMLInputElement | null>(null);
  const slidesRef = useRef<PostSlide[]>([]);
  slidesRef.current = slides;

  const dragRef = useRef<
    | {
        mode: 'layer';
        pointerId: number;
        layerId: string;
        startClientX: number;
        startClientY: number;
        origX: number;
        origY: number;
      }
    | {
        mode: 'bg';
        pointerId: number;
        startClientX: number;
        startClientY: number;
        origPanX: number;
        origPanY: number;
      }
    | null
  >(null);

  useEffect(() => {
    return () => {
      for (const s of slidesRef.current) {
        s.photoAsset?.dispose();
      }
    };
  }, []);

  const currentRatio = useMemo(
    () => POST_RATIOS.find((r) => r.id === ratioId) ?? POST_RATIOS[0],
    [ratioId]
  );

  const selectedLayer = useMemo(
    () => layers.find((l) => l.id === selectedLayerId) ?? null,
    [layers, selectedLayerId]
  );

  const clampBgPan = useCallback(
    (panX: number, panY: number, zoom: number, asset: LoadedImageAsset | null) => {
      if (!asset) return { panX: 0, panY: 0 };
      const coverScale = Math.max(
        currentRatio.width / Math.max(1, asset.width),
        currentRatio.height / Math.max(1, asset.height)
      );
      const scale = coverScale * Math.max(1, zoom);
      const maxX = Math.max(0, (asset.width * scale - currentRatio.width) / 2);
      const maxY = Math.max(0, (asset.height * scale - currentRatio.height) / 2);
      return {
        panX: Math.max(-maxX, Math.min(maxX, panX)),
        panY: Math.max(-maxY, Math.min(maxY, panY)),
      };
    },
    [currentRatio.width, currentRatio.height]
  );

  const loadPhotosIntoSlides = useCallback(
    async (files: File[]) => {
      if (files.length === 0) return;
      const loadedAssets: LoadedImageAsset[] = [];
      for (const file of files) {
        try {
          loadedAssets.push(await loadImageAsset(file));
        } catch {
          // Skip a file that failed to decode; keep the rest of the batch going.
        }
      }
      if (loadedAssets.length === 0) return;

      let firstNewSlideId: string | null = null;

      setSlides((prev) => {
        const next = [...prev];
        let assetIdx = 0;
        const activeIdx = next.findIndex((s) => s.id === activeSlideId);
        if (activeIdx >= 0 && !next[activeIdx].photoAsset) {
          next[activeIdx] = {
            ...next[activeIdx],
            photoAsset: loadedAssets[0],
            bgZoom: 1,
            bgPanX: 0,
            bgPanY: 0,
          };
          firstNewSlideId = next[activeIdx].id;
          assetIdx = 1;
        }
        const appended: PostSlide[] = [];
        for (; assetIdx < loadedAssets.length; assetIdx++) {
          const slide = { ...createEmptySlide(), photoAsset: loadedAssets[assetIdx] };
          appended.push(slide);
          if (firstNewSlideId === null) firstNewSlideId = slide.id;
        }
        return [...next, ...appended];
      });

      if (firstNewSlideId) setActiveSlideId(firstNewSlideId);
    },
    [activeSlideId]
  );

  useEffect(() => {
    if (!incomingAsset) return;
    const files = incomingAsset.files?.length ? incomingAsset.files : [incomingAsset.file];
    onConsumeIncoming();
    void loadPhotosIntoSlides(files);
  }, [incomingAsset, onConsumeIncoming, loadPhotosIntoSlides]);

  // Ensure fonts loaded whenever active layer font changes
  useEffect(() => {
    if (!selectedLayer) return;
    void ensureFontReadyForCanvas(
      selectedLayer.fontFamily,
      selectedLayer.fontWeight,
      selectedLayer.fontSize
    ).then(() => setFontTick((t) => t + 1));
  }, [selectedLayer?.fontFamily, selectedLayer?.fontWeight, selectedLayer?.fontSize]);

  const renderSlideScene = useCallback(
    (
      ctx: CanvasRenderingContext2D,
      outW: number,
      outH: number,
      highQualityExport: boolean,
      slide: PostSlide
    ) => {
      const scale = outW / currentRatio.width;
      ctx.save();
      ctx.clearRect(0, 0, outW, outH);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';

      renderAdjustedBackdrop(ctx, outW, outH, slide.adjustments, (targetCtx) => {
        const photo = slide.photoAsset;
        if (!photo) {
          const grad = targetCtx.createLinearGradient(0, 0, outW, outH);
          grad.addColorStop(0, '#18181b');
          grad.addColorStop(0.5, '#1e1b4b');
          grad.addColorStop(1, '#09090b');
          targetCtx.fillStyle = grad;
          targetCtx.fillRect(0, 0, outW, outH);
          return;
        }

        const coverScale = Math.max(
          currentRatio.width / Math.max(1, photo.width),
          currentRatio.height / Math.max(1, photo.height)
        );
        const logicalImgScale = coverScale * slide.bgZoom;
        const clamped = clampBgPan(slide.bgPanX, slide.bgPanY, slide.bgZoom, photo);

        const destW = photo.width * logicalImgScale * scale;
        const destH = photo.height * logicalImgScale * scale;

        const prepared = highQualityExport
          ? prepareHighQualitySource(photo.drawable, photo.width, photo.height, destW, destH)
          : {
              drawable: photo.drawable,
              width: photo.width,
              height: photo.height,
            };

        const drawX = (currentRatio.width / 2 + clamped.panX) * scale - destW / 2;
        const drawY = (currentRatio.height / 2 + clamped.panY) * scale - destH / 2;
        targetCtx.drawImage(prepared.drawable, drawX, drawY, destW, destH);
      });

      for (const layer of slide.layers) {
        drawTextLayer(ctx, layer, scale);
      }

      ctx.restore();
    },
    [clampBgPan, currentRatio.height, currentRatio.width]
  );

  // Redraw preview canvas at logical resolution (1080x1350 etc.)
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== currentRatio.width || canvas.height !== currentRatio.height) {
      canvas.width = currentRatio.width;
      canvas.height = currentRatio.height;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    renderSlideScene(ctx, currentRatio.width, currentRatio.height, false, activeSlide);
  }, [currentRatio.width, currentRatio.height, renderSlideScene, fontTick, activeSlide]);

  const handleAddTextLayer = () => {
    const next = createDefaultTextLayer(
      currentRatio.width,
      currentRatio.height,
      layers.length + 1
    );
    // Offset slightly if multiple added
    if (layers.length > 0) {
      next.y = Math.max(140, Math.min(currentRatio.height - 140, next.y - (layers.length % 4) * 90));
    }
    updateActiveSlide((s) => ({ layers: [...s.layers, next] }));
    setSelectedLayerId(next.id);
    setActivePanelTab('text');
  };

  const handleDuplicateLayer = () => {
    if (!selectedLayer) return;
    const copy: TextLayer = {
      ...selectedLayer,
      id: `txt_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      x: Math.min(currentRatio.width - 80, selectedLayer.x + 30),
      y: Math.min(currentRatio.height - 80, selectedLayer.y + 45),
    };
    updateActiveSlide((s) => ({ layers: [...s.layers, copy] }));
    setSelectedLayerId(copy.id);
  };

  const handleDeleteLayer = useCallback(
    (id: string) => {
      const rem = layers.filter((l) => l.id !== id);
      updateActiveSlide({ layers: rem });
      setSelectedLayerId((cur) => (cur === id ? rem[rem.length - 1]?.id ?? null : cur));
    },
    [layers, updateActiveSlide]
  );

  // Keyboard ergonomics: arrows nudge the selected text layer (2px, Shift = 10px),
  // Delete/Backspace remove it, Escape deselects. Disabled while typing in a field.
  useEffect(() => {
    if (!selectedLayerId) return;
    const maxX = currentRatio.width - 20;
    const maxY = currentRatio.height - 20;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      if (isTypingTarget(e.target)) return;
      // Modules stay mounted while hidden; only the visible one may react.
      if (!rootRef.current || rootRef.current.getClientRects().length === 0) return;

      if (ARROW_KEYS.has(e.key)) {
        e.preventDefault();
        const step = e.shiftKey ? 10 : 2;
        const dx = e.key === 'ArrowLeft' ? -step : e.key === 'ArrowRight' ? step : 0;
        const dy = e.key === 'ArrowUp' ? -step : e.key === 'ArrowDown' ? step : 0;
        updateActiveSlide((s) => ({
          layers: s.layers.map((l) =>
            l.id === selectedLayerId
              ? {
                  ...l,
                  x: Math.max(20, Math.min(maxX, l.x + dx)),
                  y: Math.max(20, Math.min(maxY, l.y + dy)),
                }
              : l
          ),
        }));
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        handleDeleteLayer(selectedLayerId);
      } else if (e.key === 'Escape') {
        setSelectedLayerId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedLayerId, currentRatio.width, currentRatio.height, handleDeleteLayer, updateActiveSlide]);

  const updateSelectedLayer = (patch: Partial<TextLayer>) => {
    if (!selectedLayerId) return;
    updateActiveSlide((s) => ({
      layers: s.layers.map((l) => (l.id === selectedLayerId ? { ...l, ...patch } : l)),
    }));
  };

  // Hit-test topmost text layer in logical coordinates
  const hitTestLayerAt = (logicalX: number, logicalY: number): TextLayer | null => {
    for (let i = layers.length - 1; i >= 0; i--) {
      const layer = layers[i];
      const b = measureTextLayerBounds(layer);
      if (
        logicalX >= b.x - 12 &&
        logicalX <= b.x + b.width + 12 &&
        logicalY >= b.y - 12 &&
        logicalY <= b.y + b.height + 12
      ) {
        return layer;
      }
    }
    return null;
  };

  const handleStagePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const logicalX = (e.clientX - rect.left) * (currentRatio.width / rect.width);
    const logicalY = (e.clientY - rect.top) * (currentRatio.height / rect.height);

    const hit = hitTestLayerAt(logicalX, logicalY);
    e.currentTarget.setPointerCapture(e.pointerId);

    if (hit) {
      setSelectedLayerId(hit.id);
      setActivePanelTab('text');
      dragRef.current = {
        mode: 'layer',
        pointerId: e.pointerId,
        layerId: hit.id,
        startClientX: e.clientX,
        startClientY: e.clientY,
        origX: hit.x,
        origY: hit.y,
      };
    } else {
      setSelectedLayerId(null);
      if (photoAsset) {
        const clamped = clampBgPan(bgPanX, bgPanY, bgZoom, photoAsset);
        dragRef.current = {
          mode: 'bg',
          pointerId: e.pointerId,
          startClientX: e.clientX,
          startClientY: e.clientY,
          origPanX: clamped.panX,
          origPanY: clamped.panY,
        };
      }
    }
  };

  const handleStagePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dx = (e.clientX - drag.startClientX) * (currentRatio.width / rect.width);
    const dy = (e.clientY - drag.startClientY) * (currentRatio.height / rect.height);

    if (drag.mode === 'layer') {
      let nextX = drag.origX + dx;
      let nextY = drag.origY + dy;

      const centerX = currentRatio.width / 2;
      const centerY = currentRatio.height / 2;
      const snapThreshold = 14;

      const snappedX = Math.abs(nextX - centerX) <= snapThreshold;
      const snappedY = Math.abs(nextY - centerY) <= snapThreshold;

      if (snappedX) nextX = centerX;
      if (snappedY) nextY = centerY;

      setSnapGuideX(snappedX);
      setSnapGuideY(snappedY);

      nextX = Math.max(20, Math.min(currentRatio.width - 20, nextX));
      nextY = Math.max(20, Math.min(currentRatio.height - 20, nextY));

      updateActiveSlide((s) => ({
        layers: s.layers.map((l) =>
          l.id === drag.layerId ? { ...l, x: Math.round(nextX), y: Math.round(nextY) } : l
        ),
      }));
    } else if (drag.mode === 'bg') {
      const clamped = clampBgPan(
        drag.origPanX + dx,
        drag.origPanY + dy,
        bgZoom,
        photoAsset
      );
      updateActiveSlide({ bgPanX: clamped.panX, bgPanY: clamped.panY });
    }
  };

  const handleStagePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.pointerId === e.pointerId) {
      dragRef.current = null;
      setSnapGuideX(false);
      setSnapGuideY(false);
    }
  };

  const renderExportCanvasForSlide = async (slide: PostSlide): Promise<HTMLCanvasElement> => {
    await ensureLayersFontsLoaded(slide.layers);
    const offscreen = document.createElement('canvas');
    offscreen.width = currentRatio.width;
    offscreen.height = currentRatio.height;
    const ctx = offscreen.getContext('2d');
    if (!ctx) throw new Error('Export Canvas oluşturulamadı.');
    renderSlideScene(ctx, currentRatio.width, currentRatio.height, true, slide);
    return offscreen;
  };

  const handleDownloadPost = async () => {
    setIsExporting(true);
    try {
      const offscreen = await renderExportCanvasForSlide(activeSlide);
      const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      const base = photoAsset ? stripExtension(photoAsset.name) : 'instagram_post';
      triggerBlobDownload(
        blob,
        `${base}_post_${currentRatio.width}x${currentRatio.height}.${ext}`
      );
    } finally {
      setIsExporting(false);
    }
  };

  const handleTransferPost = async (target: ModuleId) => {
    setIsExporting(true);
    try {
      const offscreen = await renderExportCanvasForSlide(activeSlide);
      const base = photoAsset ? `${stripExtension(photoAsset.name)}_post` : 'post_tasarim';
      const file = await canvasToFile(offscreen, base, 'png', 96);
      onTransferToModule(target, file);
    } finally {
      setIsExporting(false);
    }
  };

  const handleDownloadAllSlidesSeparately = async () => {
    setIsExporting(true);
    try {
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      for (let i = 0; i < slides.length; i++) {
        const slide = slides[i];
        const offscreen = await renderExportCanvasForSlide(slide);
        const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);
        const base = slide.photoAsset ? stripExtension(slide.photoAsset.name) : `slayt_${i + 1}`;
        triggerBlobDownload(
          blob,
          `${base}_post_${i + 1}_${currentRatio.width}x${currentRatio.height}.${ext}`
        );
      }
    } finally {
      setIsExporting(false);
    }
  };

  const handleDownloadAllSlidesZip = async () => {
    setIsExporting(true);
    try {
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      const zip = new JSZip();
      for (let i = 0; i < slides.length; i++) {
        const slide = slides[i];
        const offscreen = await renderExportCanvasForSlide(slide);
        const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);
        const base = slide.photoAsset ? stripExtension(slide.photoAsset.name) : `slayt_${i + 1}`;
        zip.file(`${base}_post_${i + 1}.${ext}`, blob);
      }
      const zipBlob = await zip.generateAsync({ type: 'blob' });
      triggerBlobDownload(zipBlob, `post_serisi_${slides.length}.zip`);
    } finally {
      setIsExporting(false);
    }
  };

  const handleApplyAdjustmentsToAllSlides = () => {
    setSlides((prev) => prev.map((s) => ({ ...s, adjustments })));
  };

  const handleCopyLayersToAllSlides = () => {
    setSlides((prev) =>
      prev.map((s) =>
        s.id === activeSlideId
          ? s
          : {
              ...s,
              layers: layers.map((l) => ({
                ...l,
                id: `txt_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
              })),
            }
      )
    );
  };

  const isAdjustmentsDefault = (
    Object.keys(DEFAULT_COLOR_ADJUSTMENTS) as (keyof ColorAdjustments)[]
  ).every((k) => adjustments[k] === DEFAULT_COLOR_ADJUSTMENTS[k]);

  const selectedBounds = useMemo(
    () => (selectedLayer ? measureTextLayerBounds(selectedLayer) : null),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [selectedLayer, fontTick]
  );

  return (
    <div
      ref={rootRef}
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
        if (files.length > 0) {
          void loadPhotosIntoSlides(files);
        }
      }}
    >
      {/* Left/Center Post Canvas Stage */}
      <div className="flex-1 min-w-0 min-h-[320px] lg:min-h-0 flex flex-col bg-zinc-950">
        {/* Top Stage Bar */}
        <div className="h-11 px-4 border-b border-zinc-800/80 flex items-center justify-between gap-2 text-xs bg-zinc-900/40 shrink-0">
          <div className="flex items-center gap-2 overflow-x-auto">
            {POST_RATIOS.map((r) => (
              <button
                key={r.id}
                type="button"
                onClick={() => setRatioId(r.id)}
                className={`px-2.5 py-1 rounded-md border text-[11px] font-medium whitespace-nowrap transition ${
                  ratioId === r.id
                    ? 'bg-indigo-600 text-white border-indigo-500'
                    : 'bg-zinc-900 text-zinc-400 border-zinc-800 hover:text-zinc-200'
                }`}
              >
                {r.label}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={handleAddTextLayer}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium transition"
            >
              <Plus className="w-3.5 h-3.5" />
              Metin Ekle
            </button>

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-zinc-800 hover:bg-zinc-700 text-zinc-100 border border-zinc-700 text-[11px] font-medium transition"
            >
              <Upload className="w-3.5 h-3.5" />
              {photoAsset ? 'Fotoğraf Ekle' : 'Fotoğraf Yükle'}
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
                if (files.length > 0) void loadPhotosIntoSlides(files);
              }}
            />
          </div>
        </div>

        {/* Post Serisi Şeridi (Carousel Strip) */}
        {slides.length > 1 && (
          <div className="h-[72px] px-3 border-b border-zinc-800/80 bg-zinc-900/60 flex items-center gap-2 overflow-x-auto shrink-0">
            {slides.map((s, idx) => {
              const active = s.id === activeSlideId;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() => {
                    setActiveSlideId(s.id);
                    setSelectedLayerId(null);
                  }}
                  title={`Slayt ${idx + 1}/${slides.length}`}
                  className={`relative shrink-0 w-14 h-14 rounded-lg overflow-hidden border-2 transition ${
                    active
                      ? 'border-indigo-500 ring-2 ring-indigo-500/40'
                      : 'border-zinc-800 hover:border-zinc-600'
                  }`}
                >
                  {s.photoAsset ? (
                    <img
                      src={s.photoAsset.previewUrl}
                      alt={`Slayt ${idx + 1}`}
                      className="w-full h-full object-cover"
                    />
                  ) : (
                    <div className="w-full h-full bg-zinc-800 flex items-center justify-center">
                      <Type className="w-4 h-4 text-zinc-500" />
                    </div>
                  )}
                  <span className="absolute bottom-0 left-0 right-0 text-center text-[8px] font-semibold py-0.5 bg-black/70 text-zinc-200">
                    Slayt {idx + 1}/{slides.length}
                  </span>
                </button>
              );
            })}
            <button
              type="button"
              onClick={() => addSlideFileInputRef.current?.click()}
              title="Fotoğraf Ekle"
              className="shrink-0 w-14 h-14 rounded-lg border-2 border-dashed border-zinc-700 hover:border-indigo-500 text-zinc-500 hover:text-indigo-400 flex flex-col items-center justify-center gap-0.5 transition"
            >
              <Plus className="w-4 h-4" />
              <span className="text-[9px] font-medium">Ekle</span>
            </button>
            <input
              ref={addSlideFileInputRef}
              type="file"
              accept={IMAGE_ACCEPT_ATTR}
              multiple
              className="hidden"
              onChange={(e) => {
                const files = Array.from(e.target.files ?? []);
                e.target.value = '';
                if (files.length > 0) void loadPhotosIntoSlides(files);
              }}
            />
          </div>
        )}

        {/* Interactive Post Canvas Container */}
        <div className="flex-1 min-h-0 flex items-center justify-center p-4 sm:p-6 bg-checkerboard relative overflow-hidden">
          {!photoAsset && layers.length === 0 ? (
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
                Instagram Post Editörü
              </h2>
              <p className="text-xs text-zinc-400 leading-relaxed mb-4">
                Fotoğraf yükleyip gerçek zamanlı renk/ışık düzenlemesi yapın, özel fontlarla
                konturlu ve gölgeli metin katmanları ekleyin.
              </p>
              <div className="flex items-center justify-center gap-2">
                <span className="inline-flex items-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-xs font-medium">
                  <Upload className="w-3.5 h-3.5" />
                  Fotoğraf Seç
                </span>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation();
                    handleAddTextLayer();
                  }}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-zinc-800 hover:bg-zinc-700 text-zinc-200 text-xs font-medium border border-zinc-700"
                >
                  <Plus className="w-3.5 h-3.5" />
                  Sadece Metinle Başla
                </button>
              </div>
            </div>
          ) : (
            <div
              onPointerDown={handleStagePointerDown}
              onPointerMove={handleStagePointerMove}
              onPointerUp={handleStagePointerUp}
              onPointerCancel={handleStagePointerUp}
              style={{
                aspectRatio: `${currentRatio.width} / ${currentRatio.height}`,
                height:
                  currentRatio.height >= currentRatio.width ? '100%' : 'auto',
                width:
                  currentRatio.width > currentRatio.height ? '100%' : 'auto',
                maxHeight: '100%',
                maxWidth: '100%',
              }}
              className="relative shadow-2xl shadow-black/75 ring-1 ring-zinc-700/80 touch-none cursor-move"
            >
              <canvas
                ref={canvasRef}
                className="w-full h-full block object-contain pointer-events-none"
              />

              {/* DOM Overlay for Magnetic Snap Lines & Selected Text Box (Never exported!) */}
              <div className="absolute inset-0 pointer-events-none overflow-hidden">
                {snapGuideX && (
                  <div className="absolute left-1/2 top-0 bottom-0 w-0.5 -translate-x-1/2 bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.9)]" />
                )}
                {snapGuideY && (
                  <div className="absolute top-1/2 left-0 right-0 h-0.5 -translate-y-1/2 bg-cyan-400 shadow-[0_0_8px_rgba(34,211,238,0.9)]" />
                )}

                {selectedBounds && (
                  <div
                    style={{
                      left: `${(selectedBounds.x / currentRatio.width) * 100}%`,
                      top: `${(selectedBounds.y / currentRatio.height) * 100}%`,
                      width: `${(selectedBounds.width / currentRatio.width) * 100}%`,
                      height: `${(selectedBounds.height / currentRatio.height) * 100}%`,
                    }}
                    className="absolute border border-dashed border-indigo-400/90 rounded-md ring-1 ring-black/40"
                  />
                )}
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Right Control Panel */}
      <aside className="w-full lg:w-[352px] xl:w-96 max-h-[46vh] lg:max-h-none shrink-0 border-t lg:border-t-0 lg:border-l border-zinc-800/90 bg-zinc-900/95 flex flex-col min-h-0">
        {/* Sub-Tabs: Text Layers vs Color Adjustments */}
        <div className="grid grid-cols-2 p-2 gap-1.5 border-b border-zinc-800/90 shrink-0 bg-zinc-950/50">
          <button
            type="button"
            onClick={() => setActivePanelTab('text')}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold transition ${
              activePanelTab === 'text'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/60'
            }`}
          >
            <Type className="w-3.5 h-3.5" />
            Metin Katmanları ({layers.length})
          </button>
          <button
            type="button"
            onClick={() => setActivePanelTab('color')}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold transition ${
              activePanelTab === 'color'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/60'
            }`}
          >
            <Sliders className="w-3.5 h-3.5" />
            Renk & Kadraj
          </button>
        </div>

        {/* Scrollable Inspector Content */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {activePanelTab === 'color' ? (
            <div className="space-y-4">
              {photoAsset && (
                <div className="space-y-2 pb-3 border-b border-zinc-800/80">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-zinc-300 font-medium flex items-center gap-1.5">
                      <ZoomIn className="w-3.5 h-3.5 text-indigo-400" />
                      Arka Plan Fotoğraf Zoom
                    </span>
                    <span className="font-mono text-zinc-400">{bgZoom.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={3}
                    step={0.02}
                    title="Çift tıkla: sıfırla (1.00x)"
                    onDoubleClick={() => {
                      updateActiveSlide({ bgZoom: 1, bgPanX: 0, bgPanY: 0 });
                    }}
                    value={bgZoom}
                    onChange={(e) => updateActiveSlide({ bgZoom: Number(e.target.value) })}
                    className="w-full"
                  />
                  <p className="text-[11px] text-zinc-500">
                    Çift tık: slider sıfırlar. Metin dışındaki boş alana tıklayıp sürükleyerek fotoğraf kadrajını kaydırabilirsiniz.
                  </p>
                </div>
              )}

              <div className="flex items-center justify-between">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Renk & Işık Ayarları
                </h3>
                <button
                  type="button"
                  onClick={() => updateActiveSlide({ adjustments: DEFAULT_COLOR_ADJUSTMENTS })}
                  disabled={isAdjustmentsDefault}
                  className="inline-flex items-center gap-1 text-[11px] text-zinc-400 hover:text-zinc-100 disabled:opacity-35 disabled:hover:text-zinc-400 disabled:cursor-default"
                >
                  <RotateCcw className="w-3 h-3" />
                  Ayarları Sıfırla
                </button>
              </div>

              {slides.length > 1 && (
                <button
                  type="button"
                  onClick={handleApplyAdjustmentsToAllSlides}
                  className="w-full inline-flex items-center justify-center gap-1.5 py-2 rounded-lg bg-indigo-600/20 border border-indigo-500 text-indigo-200 text-[11px] font-medium hover:bg-indigo-600/30 transition"
                >
                  <Sliders className="w-3.5 h-3.5" />
                  Bu Renk Ayarlarını Tüm Slaytlara Uygula
                </button>
              )}

              {(
                [
                  { key: 'brightness', label: 'Parlaklık', min: -100, max: 100 },
                  { key: 'contrast', label: 'Kontrast', min: -100, max: 100 },
                  { key: 'saturation', label: 'Doygunluk', min: -100, max: 100 },
                  { key: 'warmth', label: 'Sıcaklık (Warmth)', min: -100, max: 100 },
                  { key: 'vignette', label: 'Vinyet (Kenar Odak)', min: 0, max: 100 },
                  { key: 'darken', label: 'Genel Karartma (Metin İçin)', min: 0, max: 80 },
                ] as {
                  key: keyof ColorAdjustments;
                  label: string;
                  min: number;
                  max: number;
                }[]
              ).map((slider) => (
                <div key={slider.key} className="space-y-1">
                  <div className="flex justify-between text-xs">
                    <span className="text-zinc-300">{slider.label}</span>
                    <span
                      className={`font-mono ${
                        adjustments[slider.key] !== DEFAULT_COLOR_ADJUSTMENTS[slider.key]
                          ? 'text-indigo-300'
                          : 'text-zinc-400'
                      }`}
                    >
                      {adjustments[slider.key] > 0 && slider.min < 0
                        ? `+${adjustments[slider.key]}`
                        : adjustments[slider.key]}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={slider.min}
                    max={slider.max}
                    title="Çift tıkla: sıfırla"
                    onDoubleClick={() =>
                      updateActiveSlide((s) => ({
                        adjustments: {
                          ...s.adjustments,
                          [slider.key]: DEFAULT_COLOR_ADJUSTMENTS[slider.key],
                        },
                      }))
                    }
                    value={adjustments[slider.key]}
                    onChange={(e) =>
                      updateActiveSlide((s) => ({
                        adjustments: {
                          ...s.adjustments,
                          [slider.key]: Number(e.target.value),
                        },
                      }))
                    }
                    className="w-full"
                  />
                </div>
              ))}
            </div>
          ) : (
            <div className="space-y-4">
              {/* Layer List + Add */}
              <div className="space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                    Metin Alanları
                  </span>
                  <button
                    type="button"
                    onClick={handleAddTextLayer}
                    className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium transition"
                  >
                    <Plus className="w-3.5 h-3.5" />
                    Yeni Metin Ekle
                  </button>
                </div>

                {slides.length > 1 && layers.length > 0 && (
                  <button
                    type="button"
                    onClick={handleCopyLayersToAllSlides}
                    className="w-full inline-flex items-center justify-center gap-1.5 py-2 rounded-lg bg-indigo-600/20 border border-indigo-500 text-indigo-200 text-[11px] font-medium hover:bg-indigo-600/30 transition"
                  >
                    <Copy className="w-3.5 h-3.5" />
                    Metin Katmanlarını Tüm Slaytlara Kopyala
                  </button>
                )}

                {layers.length === 0 ? (
                  <div className="rounded-xl border border-dashed border-zinc-800 p-4 text-center text-xs text-zinc-400">
                    Henüz metin eklenmedi. Üstteki <strong>"Yeni Metin Ekle"</strong> butonuna tıklayın.
                  </div>
                ) : (
                  <div className="space-y-1.5 max-h-32 overflow-y-auto pr-1">
                    {layers.map((l, idx) => {
                      const active = l.id === selectedLayerId;
                      return (
                        <div
                          key={l.id}
                          role="button"
                          tabIndex={0}
                          onClick={() => setSelectedLayerId(l.id)}
                          onKeyDown={(e) => {
                            if (e.target !== e.currentTarget) return;
                            if (e.key === 'Enter' || e.key === ' ') {
                              e.preventDefault();
                              setSelectedLayerId(l.id);
                            }
                          }}
                          className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border cursor-pointer text-xs transition ${
                            active
                              ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100'
                              : 'bg-zinc-950/70 border-zinc-800 text-zinc-300 hover:border-zinc-700'
                          }`}
                        >
                          <span className="truncate flex-1">
                            #{idx + 1} {l.text.trim() || '(Boş Metin)'}
                          </span>
                          <button
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteLayer(l.id);
                            }}
                            title="Katmanı Sil (Delete)"
                            aria-label={`Metin #${idx + 1} sil`}
                            className="text-zinc-500 hover:text-rose-400 p-0.5"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </div>
                      );
                    })}
                  </div>
                )}
                {layers.length > 0 && (
                  <p className="flex items-start gap-1.5 text-[10px] leading-snug text-zinc-500">
                    <Keyboard className="w-3 h-3 mt-px shrink-0" />
                    Seçili metin: ok tuşları 2px, Shift + ok 10px kaydırır · Delete siler · Esc seçimi
                    kaldırır (yazı alanı odaklıyken devre dışı).
                  </p>
                )}
              </div>

              {/* Active Text Layer Inspector */}
              {selectedLayer && (
                <div className="space-y-4 pt-3 border-t border-zinc-800/80">
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <label className="text-xs font-medium text-zinc-300">
                        Metin İçeriği
                      </label>
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={handleDuplicateLayer}
                          className="inline-flex items-center gap-1 text-[11px] text-zinc-300 hover:text-white bg-zinc-800 px-2 py-0.5 rounded"
                        >
                          <Copy className="w-3 h-3" />
                          Kopyala
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDeleteLayer(selectedLayer.id)}
                          className="inline-flex items-center gap-1 text-[11px] text-rose-300 hover:text-rose-200 bg-rose-500/15 px-2 py-0.5 rounded"
                        >
                          <Trash2 className="w-3 h-3" />
                          Sil
                        </button>
                      </div>
                    </div>
                    <div className="flex items-center justify-between gap-2 text-[11px] text-zinc-400">
                      <span className="font-mono">
                        X {Math.round(selectedLayer.x)} · Y {Math.round(selectedLayer.y)}
                      </span>
                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          onClick={() =>
                            updateSelectedLayer({ x: Math.round(currentRatio.width / 2) })
                          }
                          className="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300"
                        >
                          Yatay Ortala
                        </button>
                        <button
                          type="button"
                          onClick={() =>
                            updateSelectedLayer({ y: Math.round(currentRatio.height / 2) })
                          }
                          className="px-2 py-0.5 rounded bg-zinc-800 hover:bg-zinc-700 text-zinc-300"
                        >
                          Dikey Ortala
                        </button>
                      </div>
                    </div>
                    <textarea
                      rows={3}
                      value={selectedLayer.text}
                      onChange={(e) => updateSelectedLayer({ text: e.target.value })}
                      placeholder="Görsel üzerindeki metni yazın..."
                      className="w-full rounded-xl bg-zinc-950 border border-zinc-800 p-2.5 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500 resize-y"
                    />
                  </div>

                  {/* Persistent External Font Picker */}
                  <FontManagerControl
                    selectedFamily={selectedLayer.fontFamily}
                    onSelectFamily={(fam) => updateSelectedLayer({ fontFamily: fam })}
                    onFontsUpdated={handleFontsUpdated}
                  />

                  {/* Weight & Alignment */}
                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <label className="block text-[11px] text-zinc-400 mb-1">
                        Kalınlık
                      </label>
                      <select
                        value={selectedLayer.fontWeight}
                        onChange={(e) =>
                          updateSelectedLayer({
                            fontWeight: Number(e.target.value) as FontWeightValue,
                          })
                        }
                        className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-2 py-1.5 text-xs text-zinc-100"
                      >
                        {WEIGHT_OPTIONS.map((w) => (
                          <option key={w.value} value={w.value}>
                            {w.label}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label className="block text-[11px] text-zinc-400 mb-1">
                        Hizalama
                      </label>
                      <div className="grid grid-cols-3 gap-1 bg-zinc-950 p-1 rounded-lg border border-zinc-800">
                        {(
                          [
                            { id: 'left', icon: AlignLeft },
                            { id: 'center', icon: AlignCenter },
                            { id: 'right', icon: AlignRight },
                          ] as const
                        ).map((al) => {
                          const Icon = al.icon;
                          return (
                            <button
                              key={al.id}
                              type="button"
                              onClick={() => updateSelectedLayer({ align: al.id })}
                              className={`py-1 rounded flex items-center justify-center ${
                                selectedLayer.align === al.id
                                  ? 'bg-indigo-600 text-white'
                                  : 'text-zinc-400 hover:text-zinc-200'
                              }`}
                            >
                              <Icon className="w-3.5 h-3.5" />
                            </button>
                          );
                        })}
                      </div>
                    </div>
                  </div>

                  {/* Size & Line Height & Wrap Width */}
                  <div className="space-y-2.5">
                    <div className="space-y-1">
                      <div className="flex justify-between text-xs">
                        <span className="text-zinc-300">Yazı Boyutu</span>
                        <span className="font-mono text-zinc-400">{selectedLayer.fontSize}px</span>
                      </div>
                      <input
                        type="range"
                        min={18}
                        max={180}
                        title="Çift tıkla: sıfırla"
                        onDoubleClick={() =>
                          updateSelectedLayer({ fontSize: LAYER_RESET_DEFAULTS.fontSize })
                        }
                        value={selectedLayer.fontSize}
                        onChange={(e) =>
                          updateSelectedLayer({ fontSize: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </div>

                    <div className="grid grid-cols-2 gap-3">
                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-zinc-400">Satır Aralığı</span>
                          <span className="font-mono text-zinc-400">
                            {selectedLayer.lineHeight.toFixed(2)}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0.95}
                          max={1.8}
                          step={0.05}
                          title="Çift tıkla: sıfırla"
                          onDoubleClick={() =>
                            updateSelectedLayer({ lineHeight: LAYER_RESET_DEFAULTS.lineHeight })
                          }
                          value={selectedLayer.lineHeight}
                          onChange={(e) =>
                            updateSelectedLayer({ lineHeight: Number(e.target.value) })
                          }
                          className="w-full"
                        />
                      </div>

                      <div className="space-y-1">
                        <div className="flex justify-between text-[11px]">
                          <span className="text-zinc-400">Satır Genişliği</span>
                          <span className="font-mono text-zinc-400">
                            {selectedLayer.maxWidth}px
                          </span>
                        </div>
                        <input
                          type="range"
                          min={240}
                          max={currentRatio.width - 40}
                          step={10}
                          title="Çift tıkla: sıfırla"
                          onDoubleClick={() =>
                            updateSelectedLayer({ maxWidth: Math.round(currentRatio.width * 0.84) })
                          }
                          value={selectedLayer.maxWidth}
                          onChange={(e) =>
                            updateSelectedLayer({ maxWidth: Number(e.target.value) })
                          }
                          className="w-full"
                        />
                      </div>
                    </div>
                  </div>

                  {/* Text Color */}
                  <div className="space-y-1.5">
                    <div className="flex items-center justify-between">
                      <span className="text-xs text-zinc-300">Yazı Rengi</span>
                      <input
                        type="color"
                        value={selectedLayer.color}
                        onChange={(e) => updateSelectedLayer({ color: e.target.value })}
                        className="w-7 h-6 rounded cursor-pointer bg-transparent border-0"
                      />
                    </div>
                    <div className="flex items-center gap-1.5 flex-wrap">
                      {QUICK_COLORS.map((hex) => (
                        <button
                          key={hex}
                          type="button"
                          onClick={() => updateSelectedLayer({ color: hex })}
                          style={{ backgroundColor: hex }}
                          className={`w-5 h-5 rounded-full border ${
                            selectedLayer.color.toUpperCase() === hex
                              ? 'ring-2 ring-indigo-400 border-white'
                              : 'border-zinc-700'
                          }`}
                        />
                      ))}
                    </div>
                  </div>

                  {/* Stroke (Kontur) */}
                  <div className="p-2.5 rounded-xl bg-zinc-950/70 border border-zinc-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-zinc-300">
                        Kontur (Dış Çizgi)
                      </span>
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-[11px] text-zinc-400">
                          {selectedLayer.strokeWidth}px
                        </span>
                        <input
                          type="color"
                          value={selectedLayer.strokeColor}
                          onChange={(e) =>
                            updateSelectedLayer({ strokeColor: e.target.value })
                          }
                          className="w-6 h-5 rounded cursor-pointer bg-transparent border-0"
                        />
                      </div>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={24}
                      step={0.5}
                      title="Çift tıkla: sıfırla"
                      onDoubleClick={() =>
                        updateSelectedLayer({ strokeWidth: LAYER_RESET_DEFAULTS.strokeWidth })
                      }
                      value={selectedLayer.strokeWidth}
                      onChange={(e) =>
                        updateSelectedLayer({ strokeWidth: Number(e.target.value) })
                      }
                      className="w-full"
                    />
                  </div>

                  {/* Shadow (Gölge) */}
                  <div className="p-2.5 rounded-xl bg-zinc-950/70 border border-zinc-800 space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-medium text-zinc-300">Gölge (Shadow)</span>
                      <input
                        type="color"
                        value={
                          selectedLayer.shadowColor.startsWith('#')
                            ? selectedLayer.shadowColor
                            : '#000000'
                        }
                        onChange={(e) =>
                          updateSelectedLayer({ shadowColor: e.target.value })
                        }
                        className="w-6 h-5 rounded cursor-pointer bg-transparent border-0"
                      />
                    </div>
                    <div className="grid grid-cols-3 gap-2 text-[11px]">
                      <div>
                        <span className="text-zinc-400 block">Bulanıklık</span>
                        <input
                          type="range"
                          min={0}
                          max={40}
                          title="Çift tıkla: sıfırla"
                          onDoubleClick={() =>
                            updateSelectedLayer({ shadowBlur: LAYER_RESET_DEFAULTS.shadowBlur })
                          }
                          value={selectedLayer.shadowBlur}
                          onChange={(e) =>
                            updateSelectedLayer({ shadowBlur: Number(e.target.value) })
                          }
                          className="w-full"
                        />
                      </div>
                      <div>
                        <span className="text-zinc-400 block">Yatay (X)</span>
                        <input
                          type="range"
                          min={-25}
                          max={25}
                          title="Çift tıkla: sıfırla"
                          onDoubleClick={() =>
                            updateSelectedLayer({ shadowOffsetX: LAYER_RESET_DEFAULTS.shadowOffsetX })
                          }
                          value={selectedLayer.shadowOffsetX}
                          onChange={(e) =>
                            updateSelectedLayer({ shadowOffsetX: Number(e.target.value) })
                          }
                          className="w-full"
                        />
                      </div>
                      <div>
                        <span className="text-zinc-400 block">Dikey (Y)</span>
                        <input
                          type="range"
                          min={-25}
                          max={25}
                          title="Çift tıkla: sıfırla"
                          onDoubleClick={() =>
                            updateSelectedLayer({ shadowOffsetY: LAYER_RESET_DEFAULTS.shadowOffsetY })
                          }
                          value={selectedLayer.shadowOffsetY}
                          onChange={(e) =>
                            updateSelectedLayer({ shadowOffsetY: Number(e.target.value) })
                          }
                          className="w-full"
                        />
                      </div>
                    </div>
                  </div>

                  {/* Optional Semi-Transparent Text Background Pill */}
                  <div className="p-2.5 rounded-xl bg-zinc-950/70 border border-zinc-800 space-y-2">
                    <label className="flex items-center justify-between cursor-pointer">
                      <span className="text-xs font-medium text-zinc-300">
                        Metin Arka Plan Kutusu
                      </span>
                      <input
                        type="checkbox"
                        checked={selectedLayer.bgEnabled}
                        onChange={(e) =>
                          updateSelectedLayer({ bgEnabled: e.target.checked })
                        }
                        className="w-4 h-4 accent-indigo-500 rounded"
                      />
                    </label>
                    {selectedLayer.bgEnabled && (
                      <div className="grid grid-cols-2 gap-2 pt-1 text-[11px]">
                        <div className="flex items-center justify-between bg-zinc-900 px-2 py-1 rounded">
                          <span className="text-zinc-400">Kutu Rengi</span>
                          <input
                            type="color"
                            value={selectedLayer.bgColor}
                            onChange={(e) =>
                              updateSelectedLayer({ bgColor: e.target.value })
                            }
                            className="w-6 h-5 bg-transparent border-0"
                          />
                        </div>
                        <div>
                          <span className="text-zinc-400 block">
                            Saydamlık (%{Math.round(selectedLayer.bgOpacity * 100)})
                          </span>
                          <input
                            type="range"
                            min={0.1}
                            max={1}
                            step={0.05}
                            title="Çift tıkla: sıfırla"
                            onDoubleClick={() =>
                              updateSelectedLayer({ bgOpacity: LAYER_RESET_DEFAULTS.bgOpacity })
                            }
                            value={selectedLayer.bgOpacity}
                            onChange={(e) =>
                              updateSelectedLayer({ bgOpacity: Number(e.target.value) })
                            }
                            className="w-full"
                          />
                        </div>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Bottom Sticky Export Footer */}
        <div className="p-3 border-t border-zinc-800/90 bg-zinc-950/90 space-y-2 shrink-0">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-1 bg-zinc-900 p-0.5 rounded-lg border border-zinc-800 text-[11px]">
              <button
                type="button"
                onClick={() => setExportFormat('jpeg')}
                className={`px-2.5 py-1 rounded-md font-medium ${
                  exportFormat === 'jpeg'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                JPG %{jpegQuality}
              </button>
              <button
                type="button"
                onClick={() => setExportFormat('png')}
                className={`px-2.5 py-1 rounded-md font-medium ${
                  exportFormat === 'png'
                    ? 'bg-indigo-600 text-white'
                    : 'text-zinc-400 hover:text-zinc-200'
                }`}
              >
                PNG
              </button>
            </div>

            <button
              type="button"
              onClick={() => handleTransferPost('story')}
              className="inline-flex items-center gap-1 text-[11px] text-indigo-300 hover:text-indigo-200"
            >
              <span>Story'ye Aktar</span>
              <ArrowRight className="w-3 h-3" />
            </button>
          </div>

          {exportFormat === 'jpeg' && (
            <div className="flex items-center gap-2 text-[11px] text-zinc-400">
              <span className="whitespace-nowrap">JPG Kalite:</span>
              <input
                type="range"
                min={65}
                max={100}
                value={jpegQuality}
                onChange={(e) => setJpegQuality(Number(e.target.value))}
                className="flex-1"
              />
              <span className="font-mono text-zinc-300 w-9 text-right">%{jpegQuality}</span>
            </div>
          )}

          <button
            type="button"
            disabled={isExporting}
            onClick={handleDownloadPost}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm shadow-indigo-600/25 transition"
          >
            <Download className="w-4 h-4" />
            {isExporting
              ? 'Dışa Aktarılıyor...'
              : `Postu İndir (${currentRatio.width}×${currentRatio.height})`}
          </button>

          {slides.length > 1 && (
            <>
              <button
                type="button"
                disabled={isExporting}
                onClick={() => void handleDownloadAllSlidesSeparately()}
                className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-emerald-700 hover:bg-emerald-600 disabled:opacity-40 text-white text-xs font-semibold shadow-sm transition"
              >
                <Download className="w-4 h-4" />
                Tüm Seriyi Ayrı Ayrı İndir ({slides.length})
              </button>
              <button
                type="button"
                disabled={isExporting}
                onClick={() => void handleDownloadAllSlidesZip()}
                className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-zinc-800 hover:bg-zinc-700 border border-zinc-700 disabled:opacity-40 text-white text-xs font-semibold transition"
              >
                <Download className="w-4 h-4" />
                Tüm Seriyi .ZIP İndir
              </button>
            </>
          )}
        </div>
      </aside>
    </div>
  );
};
