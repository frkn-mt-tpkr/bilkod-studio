import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Check,
  Upload,
  Eye,
  EyeOff,
  Plus,
  Trash2,
  AlignLeft,
  AlignCenter,
  AlignRight,
  Download,
  Frame,
  Keyboard,
  MessageSquareQuote,
  LayoutTemplate,
  Type,
  TriangleAlert,
  ZoomIn,
} from 'lucide-react';
import {
  ExportFormat,
  FontWeightValue,
  TextLayer,
  TransferredAsset,
} from '../types/studio';
import {
  BUILTIN_FONTS,
  buildCanvasFontString,
  ensureFontReadyForCanvas,
} from '../utils/fontStore';
import {
  IMAGE_ACCEPT_ATTR,
  LoadedImageAsset,
  isSupportedImageFile,
  loadImageAsset,
  stripExtension,
} from '../utils/imageLoader';
import {
  canvasToBlobAsync,
  computeAutoFitText,
  drawRoundedRectPath,
  drawTextLayer,
  ensureLayersFontsLoaded,
  hexToRgba,
  measureTextLayerBounds,
  prepareHighQualitySource,
  triggerBlobDownload,
} from '../utils/canvasExport';
import { FontManagerControl } from '../components/FontManagerControl';

const STORY_W = 1080;
const STORY_H = 1920;

export type StoryTemplateId =
  | 'classic-card'
  | 'glass-card'
  | 'editorial-band'
  | 'dark-gradient'
  | 'modern-frame'
  | 'quote-announce';

interface StoryTemplateSpec {
  id: StoryTemplateId;
  name: string;
  subtitle: string;
  defaultBadge: string;
  defaultTextColor: string;
  defaultCardColor: string;
  defaultAccentColor: string;
  defaultCardOpacity: number;
  defaultStrokeWidth: number;
  defaultStrokeColor: string;
  // Fixed logical box in 1080x1920 where the question card & inner text live
  cardBox: { x: number; y: number; w: number; h: number };
  textBox: { x: number; y: number; w: number; h: number };
}

const STORY_TEMPLATES: StoryTemplateSpec[] = [
  {
    id: 'classic-card',
    name: '1. Sabit Üst Soru Kartı',
    subtitle: 'Klasik Soru-Cevap Kartı',
    defaultBadge: 'GÜNÜN SORUSU',
    defaultTextColor: '#09090B',
    defaultCardColor: '#FFFFFF',
    defaultAccentColor: '#4F46E5',
    defaultCardOpacity: 0.96,
    defaultStrokeWidth: 0,
    defaultStrokeColor: '#FFFFFF',
    cardBox: { x: 84, y: 290, w: 912, h: 430 },
    textBox: { x: 136, y: 390, w: 808, h: 290 },
  },
  {
    id: 'glass-card',
    name: '2. Cam Efektli Soru Başlığı',
    subtitle: 'Buzlu Cam (Glassmorphism)',
    defaultBadge: 'SORU & CEVAP',
    defaultTextColor: '#FFFFFF',
    defaultCardColor: '#18181B',
    defaultAccentColor: '#818CF8',
    defaultCardOpacity: 0.62,
    defaultStrokeWidth: 0,
    defaultStrokeColor: '#09090B',
    cardBox: { x: 76, y: 295, w: 928, h: 435 },
    textBox: { x: 132, y: 395, w: 816, h: 295 },
  },
  {
    id: 'editorial-band',
    name: '3. Üst Bant Editoryal Soru',
    subtitle: 'Tam Genişlik Dergi Bandı',
    defaultBadge: 'SİZCE HANGİSİ?',
    defaultTextColor: '#FFFFFF',
    defaultCardColor: '#09090B',
    defaultAccentColor: '#F59E0B',
    defaultCardOpacity: 0.84,
    defaultStrokeWidth: 0,
    defaultStrokeColor: '#09090B',
    cardBox: { x: 0, y: 255, w: 1080, h: 430 },
    textBox: { x: 96, y: 355, w: 888, h: 290 },
  },
  {
    id: 'dark-gradient',
    name: '4. Minimal Karanlık Gradient',
    subtitle: 'Sinematik Üst Geçişli Soru',
    defaultBadge: 'HAFTANIN SORUSU',
    defaultTextColor: '#FFFFFF',
    defaultCardColor: '#09090B',
    defaultAccentColor: '#38BDF8',
    defaultCardOpacity: 0.88,
    defaultStrokeWidth: 2,
    defaultStrokeColor: '#09090B',
    cardBox: { x: 80, y: 280, w: 920, h: 450 },
    textBox: { x: 110, y: 375, w: 860, h: 320 },
  },
  {
    id: 'modern-frame',
    name: '5. Çerçeveli Modern Story',
    subtitle: 'İnce Çerçeve (Başlıklı/Sorusuz)',
    defaultBadge: '',
    defaultTextColor: '#FFFFFF',
    defaultCardColor: '#09090B',
    defaultAccentColor: '#E4E4E7',
    defaultCardOpacity: 0.55,
    defaultStrokeWidth: 2.5,
    defaultStrokeColor: '#09090B',
    cardBox: { x: 90, y: 285, w: 900, h: 360 },
    textBox: { x: 126, y: 325, w: 828, h: 280 },
  },
  {
    id: 'quote-announce',
    name: '6. Duyuru / Alıntı Story',
    subtitle: 'Vurgulu Başlık & Alıntı Kartı',
    defaultBadge: 'DUYURU',
    defaultTextColor: '#FAFAFA',
    defaultCardColor: '#1E1B4B',
    defaultAccentColor: '#A78BFA',
    defaultCardOpacity: 0.9,
    defaultStrokeWidth: 0,
    defaultStrokeColor: '#09090B',
    cardBox: { x: 84, y: 295, w: 912, h: 455 },
    textBox: { x: 140, y: 400, w: 800, h: 310 },
  },
];

const WEIGHT_OPTIONS: { value: FontWeightValue; label: string }[] = [
  { value: 400, label: 'Normal (400)' },
  { value: 500, label: 'Medium (500)' },
  { value: 600, label: 'SemiBold (600)' },
  { value: 700, label: 'Bold (700)' },
  { value: 800, label: 'ExtraBold (800)' },
  { value: 900, label: 'Black (900)' },
];

interface QuestionStyleState {
  badgeText: string;
  fontFamily: string;
  preferredFontSize: number;
  fontWeight: FontWeightValue;
  align: 'left' | 'center' | 'right';
  lineHeight: number;
  textColor: string;
  cardColor: string;
  accentColor: string;
  cardOpacity: number;
  yOffset: number; // -40 .. +160 logical px within safe zone
  strokeWidth: number;
  strokeColor: string;
  shadowBlur: number;
  shadowColor: string;
  shadowOffsetX: number;
  shadowOffsetY: number;
}

// ── Instagram Story UI conflict zones (logical 1080x1920 space) ─────────────
// DOM/preview-only analysis: nothing here is ever drawn into the canvas/export.
const IG_TOP_DANGER_Y = 220;
const IG_BOTTOM_DANGER_Y = 1700;
const IG_STICKER_ZONE = { x: 130, y: 1020, w: 820, h: 540 };

type OverlapReason = 'top' | 'bottom' | 'sticker';

const OVERLAP_REASON_LABEL: Record<OverlapReason, string> = {
  top: 'Üst profil çubuğu alanı',
  bottom: 'Alt yanıt çubuğu alanı',
  sticker: 'Anket / şık / soru çıkartması alanı',
};

const OVERLAP_BADGE_TEXT = 'Metin Instagram etkileşim alanıyla çakışıyor';

interface LayerOverlapInfo {
  layerId: string;
  index: number;
  reasons: OverlapReason[];
  box: { x: number; y: number; width: number; height: number };
}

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

interface StoryStudioModuleProps {
  incomingAsset: TransferredAsset | null;
  onConsumeIncoming: () => void;
}

export const StoryStudioModule: React.FC<StoryStudioModuleProps> = ({
  incomingAsset,
  onConsumeIncoming,
}) => {
  const [bgAsset, setBgAsset] = useState<LoadedImageAsset | null>(null);
  const [customFrameAsset, setCustomFrameAsset] = useState<LoadedImageAsset | null>(null);

  const [bgZoom, setBgZoom] = useState<number>(1);
  const [bgPanX, setBgPanX] = useState<number>(0);
  const [bgPanY, setBgPanY] = useState<number>(0);
  const [bgDarken, setBgDarken] = useState<number>(12);

  const [templateId, setTemplateId] = useState<StoryTemplateId>('classic-card');
  const [questionText, setQuestionText] = useState<string>(
    'Bu konu hakkında senin fikrin ne? Aşağıdaki şıklardan birini seç!'
  );

  const [qStyle, setQStyle] = useState<QuestionStyleState>(() => {
    const t = STORY_TEMPLATES[0];
    return {
      badgeText: t.defaultBadge,
      fontFamily: BUILTIN_FONTS[0].familyExpr,
      preferredFontSize: 52,
      fontWeight: 700,
      align: 'center',
      lineHeight: 1.24,
      textColor: t.defaultTextColor,
      cardColor: t.defaultCardColor,
      accentColor: t.defaultAccentColor,
      cardOpacity: t.defaultCardOpacity,
      yOffset: 0,
      strokeWidth: t.defaultStrokeWidth,
      strokeColor: t.defaultStrokeColor,
      shadowBlur: 0,
      shadowColor: '#000000',
      shadowOffsetX: 0,
      shadowOffsetY: 2,
    };
  });

  // Extra free text layers (optional alongside the fixed question box)
  const [extraLayers, setExtraLayers] = useState<TextLayer[]>([]);
  const [selectedExtraId, setSelectedExtraId] = useState<string | null>(null);

  // Safe Zone Overlay toggle (preview ONLY — NEVER drawn into canvas or export!)
  const [showSafeZone, setShowSafeZone] = useState<boolean>(true);
  const [activeTab, setActiveTab] = useState<'question' | 'templates' | 'extra'>('question');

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
  const bgInputRef = useRef<HTMLInputElement | null>(null);
  const frameInputRef = useRef<HTMLInputElement | null>(null);

  const bgAssetRef = useRef<LoadedImageAsset | null>(null);
  bgAssetRef.current = bgAsset;
  const frameAssetRef = useRef<LoadedImageAsset | null>(null);
  frameAssetRef.current = customFrameAsset;

  const dragRef = useRef<
    | {
        mode: 'extra';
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
      bgAssetRef.current?.dispose();
      frameAssetRef.current?.dispose();
    };
  }, []);

  const currentTemplate = useMemo(
    () => STORY_TEMPLATES.find((t) => t.id === templateId) ?? STORY_TEMPLATES[0],
    [templateId]
  );

  const selectedExtraLayer = useMemo(
    () => extraLayers.find((l) => l.id === selectedExtraId) ?? null,
    [extraLayers, selectedExtraId]
  );

  const selectTemplate = (spec: StoryTemplateSpec) => {
    setTemplateId(spec.id);
    setQStyle((prev) => ({
      ...prev,
      badgeText: spec.defaultBadge,
      textColor: spec.defaultTextColor,
      cardColor: spec.defaultCardColor,
      accentColor: spec.defaultAccentColor,
      cardOpacity: spec.defaultCardOpacity,
      strokeWidth: spec.defaultStrokeWidth,
      strokeColor: spec.defaultStrokeColor,
      yOffset: 0,
    }));
  };

  const clampBgPan = useCallback(
    (panX: number, panY: number, zoom: number, asset: LoadedImageAsset | null) => {
      if (!asset) return { panX: 0, panY: 0 };
      const coverScale = Math.max(
        STORY_W / Math.max(1, asset.width),
        STORY_H / Math.max(1, asset.height)
      );
      const scale = coverScale * Math.max(1, zoom);
      const maxX = Math.max(0, (asset.width * scale - STORY_W) / 2);
      const maxY = Math.max(0, (asset.height * scale - STORY_H) / 2);
      return {
        panX: Math.max(-maxX, Math.min(maxX, panX)),
        panY: Math.max(-maxY, Math.min(maxY, panY)),
      };
    },
    []
  );

  const loadBackgroundFile = useCallback(async (file: File) => {
    const asset = await loadImageAsset(file);
    setBgAsset((prev) => {
      prev?.dispose();
      return asset;
    });
    setBgZoom(1);
    setBgPanX(0);
    setBgPanY(0);
  }, []);

  const loadCustomFrameFile = useCallback(async (file: File) => {
    const asset = await loadImageAsset(file);
    setCustomFrameAsset((prev) => {
      prev?.dispose();
      return asset;
    });
  }, []);

  useEffect(() => {
    if (!incomingAsset) return;
    const f = incomingAsset.file;
    onConsumeIncoming();
    void loadBackgroundFile(f);
  }, [incomingAsset, onConsumeIncoming, loadBackgroundFile]);

  // Preload question font whenever changed
  useEffect(() => {
    void ensureFontReadyForCanvas(
      qStyle.fontFamily,
      qStyle.fontWeight,
      qStyle.preferredFontSize
    ).then(() => setFontTick((t) => t + 1));
  }, [qStyle.fontFamily, qStyle.fontWeight, qStyle.preferredFontSize]);

  // Auto-fit question calculation in logical 1080x1920 space
  const autoFitStats = useMemo(() => {
    return computeAutoFitText({
      text: questionText,
      maxWidth: currentTemplate.textBox.w,
      maxHeight: currentTemplate.textBox.h,
      preferredFontSize: qStyle.preferredFontSize,
      minFontSize: 22,
      fontWeight: qStyle.fontWeight,
      fontFamily: qStyle.fontFamily,
      lineHeight: qStyle.lineHeight,
    });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    questionText,
    currentTemplate.textBox.w,
    currentTemplate.textBox.h,
    qStyle.preferredFontSize,
    qStyle.fontWeight,
    qStyle.fontFamily,
    qStyle.lineHeight,
    fontTick,
  ]);

  const questionTruncated =
    autoFitStats.lines.some((ln) => ln.endsWith('…')) &&
    !questionText.trimEnd().endsWith('…');
  const autoFitShrunk =
    autoFitStats.lines.length > 0 &&
    autoFitStats.fontSize < Math.round(qStyle.preferredFontSize);

  /**
   * Pure scene renderer used by BOTH preview canvas AND clean offscreen PNG/JPG export.
   * Safe-zone guides are NEVER part of this function, making guide leakage 100% impossible.
   */
  const renderStoryScene = useCallback(
    (ctx: CanvasRenderingContext2D, highQualityExport: boolean) => {
      ctx.save();
      ctx.clearRect(0, 0, STORY_W, STORY_H);
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';

      // 1. Background Photo or Rich Studio Gradient
      const drawBackdropPhoto = (targetCtx: CanvasRenderingContext2D) => {
        if (!bgAsset) {
          const grad = targetCtx.createLinearGradient(0, 0, STORY_W, STORY_H);
          grad.addColorStop(0, '#18181b');
          grad.addColorStop(0.45, '#1e1b4b');
          grad.addColorStop(1, '#09090b');
          targetCtx.fillStyle = grad;
          targetCtx.fillRect(0, 0, STORY_W, STORY_H);
          return;
        }

        const coverScale = Math.max(
          STORY_W / Math.max(1, bgAsset.width),
          STORY_H / Math.max(1, bgAsset.height)
        );
        const imgScale = coverScale * bgZoom;
        const clamped = clampBgPan(bgPanX, bgPanY, bgZoom, bgAsset);
        const destW = bgAsset.width * imgScale;
        const destH = bgAsset.height * imgScale;

        const prepared = highQualityExport
          ? prepareHighQualitySource(
              bgAsset.drawable,
              bgAsset.width,
              bgAsset.height,
              destW,
              destH
            )
          : {
              drawable: bgAsset.drawable,
              width: bgAsset.width,
              height: bgAsset.height,
            };

        const drawX = STORY_W / 2 + clamped.panX - destW / 2;
        const drawY = STORY_H / 2 + clamped.panY - destH / 2;
        targetCtx.drawImage(prepared.drawable, drawX, drawY, destW, destH);
      };

      drawBackdropPhoto(ctx);

      if (bgDarken > 0) {
        ctx.fillStyle = `rgba(0, 0, 0, ${((bgDarken / 100) * 0.85).toFixed(3)})`;
        ctx.fillRect(0, 0, STORY_W, STORY_H);
      }

      // 2. Template Geometry & Question Area
      const yShift = qStyle.yOffset;
      const cBox = {
        x: currentTemplate.cardBox.x,
        y: currentTemplate.cardBox.y + yShift,
        w: currentTemplate.cardBox.w,
        h: currentTemplate.cardBox.h,
      };
      const hasBadge = qStyle.badgeText.trim().length > 0;
      const tBox = {
        x: currentTemplate.textBox.x,
        y: (hasBadge ? currentTemplate.textBox.y : currentTemplate.cardBox.y + 45) + yShift,
        w: currentTemplate.textBox.w,
        h: hasBadge ? currentTemplate.textBox.h : currentTemplate.cardBox.h - 90,
      };

      const hasQuestion = questionText.trim().length > 0;

      if (currentTemplate.id === 'modern-frame') {
        // Architectural Modern Inset Frame
        ctx.save();
        drawRoundedRectPath(ctx, 44, 228, STORY_W - 88, STORY_H - 456, 36);
        ctx.strokeStyle = hexToRgba(qStyle.accentColor, 0.78);
        ctx.lineWidth = 3;
        ctx.stroke();

        // Subtle inner corner glow
        drawRoundedRectPath(ctx, 56, 240, STORY_W - 112, STORY_H - 480, 28);
        ctx.strokeStyle = hexToRgba(qStyle.accentColor, 0.22);
        ctx.lineWidth = 1.5;
        ctx.stroke();
        ctx.restore();

        if (hasQuestion) {
          ctx.save();
          drawRoundedRectPath(ctx, cBox.x, cBox.y, cBox.w, cBox.h, 28);
          ctx.fillStyle = hexToRgba(qStyle.cardColor, qStyle.cardOpacity);
          ctx.fill();
          ctx.restore();
        }
      } else if (currentTemplate.id === 'dark-gradient') {
        // Smooth Top Cinematic Gradient
        ctx.save();
        const gradEnd = Math.min(STORY_H, cBox.y + cBox.h + 260);
        const topGrad = ctx.createLinearGradient(0, 0, 0, gradEnd);
        topGrad.addColorStop(0, hexToRgba(qStyle.cardColor, Math.min(0.96, qStyle.cardOpacity + 0.08)));
        topGrad.addColorStop(0.62, hexToRgba(qStyle.cardColor, qStyle.cardOpacity * 0.78));
        topGrad.addColorStop(1, hexToRgba(qStyle.cardColor, 0));
        ctx.fillStyle = topGrad;
        ctx.fillRect(0, 0, STORY_W, gradEnd);

        // Minimal accent bar above question
        if (hasQuestion || hasBadge) {
          drawRoundedRectPath(ctx, STORY_W / 2 - 48, cBox.y + 18, 96, 6, 3);
          ctx.fillStyle = qStyle.accentColor;
          ctx.fill();
        }
        ctx.restore();
      } else if (currentTemplate.id === 'glass-card') {
        // Frosted Glassmorphism Card (real blurred backdrop clip!)
        if (hasQuestion || hasBadge) {
          ctx.save();
          drawRoundedRectPath(ctx, cBox.x, cBox.y, cBox.w, cBox.h, 40);
          ctx.clip();
          if ('filter' in ctx) {
            ctx.filter = 'blur(22px)';
          }
          drawBackdropPhoto(ctx);
          ctx.filter = 'none';
          ctx.fillStyle = hexToRgba(qStyle.cardColor, qStyle.cardOpacity);
          ctx.fillRect(cBox.x, cBox.y, cBox.w, cBox.h);
          ctx.restore();

          // Luminous glass border
          ctx.save();
          drawRoundedRectPath(ctx, cBox.x, cBox.y, cBox.w, cBox.h, 40);
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.34)';
          ctx.lineWidth = 2.5;
          ctx.stroke();
          ctx.restore();
        }
      } else if (currentTemplate.id === 'editorial-band') {
        if (hasQuestion || hasBadge) {
          ctx.save();
          ctx.fillStyle = hexToRgba(qStyle.cardColor, qStyle.cardOpacity);
          ctx.fillRect(cBox.x, cBox.y, cBox.w, cBox.h);

          ctx.fillStyle = qStyle.accentColor;
          ctx.fillRect(0, cBox.y, STORY_W, 6);
          ctx.fillRect(0, cBox.y + cBox.h - 4, STORY_W, 4);
          ctx.restore();
        }
      } else if (currentTemplate.id === 'quote-announce') {
        if (hasQuestion || hasBadge) {
          ctx.save();
          ctx.shadowColor = 'rgba(0, 0, 0, 0.42)';
          ctx.shadowBlur = 36;
          ctx.shadowOffsetY = 14;
          drawRoundedRectPath(ctx, cBox.x, cBox.y, cBox.w, cBox.h, 36);
          ctx.fillStyle = hexToRgba(qStyle.cardColor, qStyle.cardOpacity);
          ctx.fill();
          ctx.restore();

          // Left vertical accent stripe + decorative quote mark
          ctx.save();
          drawRoundedRectPath(ctx, cBox.x + 28, cBox.y + 38, 8, cBox.h - 76, 4);
          ctx.fillStyle = qStyle.accentColor;
          ctx.fill();

          ctx.font = '800 96px Georgia, serif';
          ctx.fillStyle = hexToRgba(qStyle.accentColor, 0.25);
          ctx.textAlign = 'right';
          ctx.fillText('“', cBox.x + cBox.w - 36, cBox.y + 106);
          ctx.restore();
        }
      } else {
        // 1. Classic Elevated Question Card ('classic-card')
        if (hasQuestion || hasBadge) {
          ctx.save();
          ctx.shadowColor = 'rgba(0, 0, 0, 0.38)';
          ctx.shadowBlur = 40;
          ctx.shadowOffsetY = 16;
          drawRoundedRectPath(ctx, cBox.x, cBox.y, cBox.w, cBox.h, 42);
          ctx.fillStyle = hexToRgba(qStyle.cardColor, qStyle.cardOpacity);
          ctx.fill();
          ctx.restore();
        }
      }

      // Draw Category / Question Pill Badge if present
      if (hasBadge && currentTemplate.id !== 'modern-frame') {
        ctx.save();
        const badgeLabel = qStyle.badgeText.trim().toLocaleUpperCase('tr-TR');
        ctx.font = buildCanvasFontString(800, 24, qStyle.fontFamily);
        const textW = ctx.measureText(badgeLabel).width;
        const pillW = Math.min(cBox.w - 80, textW + 56);
        const pillH = 48;
        const pillX = cBox.x + (cBox.w - pillW) / 2;
        const pillY =
          currentTemplate.id === 'classic-card' ? cBox.y - pillH / 2 + 8 : cBox.y + 30;

        drawRoundedRectPath(ctx, pillX, pillY, pillW, pillH, 24);
        ctx.fillStyle = qStyle.accentColor;
        ctx.fill();

        ctx.fillStyle = '#FFFFFF';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(badgeLabel, pillX + pillW / 2, pillY + pillH / 2 + 1);
        ctx.restore();
      }

      // 3. Draw Auto-Fitted Question Text inside Fixed Question Zone (`tBox`)
      if (hasQuestion) {
        const fitted = computeAutoFitText({
          text: questionText,
          maxWidth: tBox.w,
          maxHeight: tBox.h,
          preferredFontSize: qStyle.preferredFontSize,
          minFontSize: 22,
          fontWeight: qStyle.fontWeight,
          fontFamily: qStyle.fontFamily,
          lineHeight: qStyle.lineHeight,
        });

        if (fitted.lines.length > 0) {
          ctx.save();
          ctx.font = buildCanvasFontString(
            qStyle.fontWeight,
            fitted.fontSize,
            qStyle.fontFamily
          );
          ctx.textAlign = qStyle.align;
          ctx.textBaseline = 'middle';
          ctx.lineJoin = 'round';
          ctx.lineCap = 'round';
          ctx.miterLimit = 2;

          const anchorX =
            qStyle.align === 'center'
              ? tBox.x + tBox.w / 2
              : qStyle.align === 'right'
              ? tBox.x + tBox.w
              : tBox.x;

          const startY =
            tBox.y + (tBox.h - fitted.totalHeight) / 2 + fitted.lineHeightPx / 2;

          const hasStroke = qStyle.strokeWidth > 0;
          const hasShadow =
            qStyle.shadowBlur > 0 ||
            qStyle.shadowOffsetX !== 0 ||
            qStyle.shadowOffsetY !== 0;

          for (let i = 0; i < fitted.lines.length; i++) {
            const ln = fitted.lines[i];
            if (!ln) continue;
            const y = startY + i * fitted.lineHeightPx;

            if (hasStroke) {
              if (hasShadow) {
                ctx.shadowColor = qStyle.shadowColor;
                ctx.shadowBlur = qStyle.shadowBlur;
                ctx.shadowOffsetX = qStyle.shadowOffsetX;
                ctx.shadowOffsetY = qStyle.shadowOffsetY;
              }
              ctx.strokeStyle = qStyle.strokeColor;
              ctx.lineWidth = qStyle.strokeWidth * 2;
              ctx.strokeText(ln, anchorX, y);

              ctx.shadowColor = 'transparent';
              ctx.shadowBlur = 0;
              ctx.shadowOffsetX = 0;
              ctx.shadowOffsetY = 0;
              ctx.fillStyle = qStyle.textColor;
              ctx.fillText(ln, anchorX, y);
            } else {
              if (hasShadow) {
                ctx.shadowColor = qStyle.shadowColor;
                ctx.shadowBlur = qStyle.shadowBlur;
                ctx.shadowOffsetX = qStyle.shadowOffsetX;
                ctx.shadowOffsetY = qStyle.shadowOffsetY;
              }
              ctx.fillStyle = qStyle.textColor;
              ctx.fillText(ln, anchorX, y);
            }
          }
          ctx.restore();
        }
      }

      // 4. Optional User-Uploaded Custom Transparent PNG Frame
      if (customFrameAsset) {
        ctx.drawImage(customFrameAsset.drawable, 0, 0, STORY_W, STORY_H);
      }

      // 5. Optional Extra Free Text Layers
      for (const extra of extraLayers) {
        drawTextLayer(ctx, extra, 1);
      }

      ctx.restore();
    },
    [
      bgAsset,
      bgDarken,
      bgPanX,
      bgPanY,
      bgZoom,
      clampBgPan,
      currentTemplate,
      customFrameAsset,
      extraLayers,
      qStyle,
      questionText,
    ]
  );

  // Redraw preview canvas
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== STORY_W || canvas.height !== STORY_H) {
      canvas.width = STORY_W;
      canvas.height = STORY_H;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    renderStoryScene(ctx, false);
  }, [renderStoryScene, fontTick]);

  const handleAddExtraLayer = () => {
    const layer: TextLayer = {
      id: `stxt_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
      text: 'Ek Bilgi / Alt Not',
      x: STORY_W / 2,
      y: 860,
      maxWidth: 880,
      fontFamily: qStyle.fontFamily,
      fontSize: 42,
      fontWeight: 600,
      align: 'center',
      lineHeight: 1.2,
      color: '#FFFFFF',
      strokeWidth: 2,
      strokeColor: '#09090B',
      shadowColor: 'rgba(0,0,0,0.6)',
      shadowBlur: 10,
      shadowOffsetX: 0,
      shadowOffsetY: 3,
      bgEnabled: false,
      bgColor: '#09090B',
      bgOpacity: 0.65,
      bgPadding: 18,
      bgRadius: 16,
    };
    setExtraLayers((prev) => [...prev, layer]);
    setSelectedExtraId(layer.id);
    setActiveTab('extra');
  };

  const updateSelectedExtra = (patch: Partial<TextLayer>) => {
    if (!selectedExtraId) return;
    setExtraLayers((prev) =>
      prev.map((l) => (l.id === selectedExtraId ? { ...l, ...patch } : l))
    );
  };

  const hitTestExtraAt = (lx: number, ly: number): TextLayer | null => {
    for (let i = extraLayers.length - 1; i >= 0; i--) {
      const l = extraLayers[i];
      const b = measureTextLayerBounds(l);
      if (
        lx >= b.x - 14 &&
        lx <= b.x + b.width + 14 &&
        ly >= b.y - 14 &&
        ly <= b.y + b.height + 14
      ) {
        return l;
      }
    }
    return null;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const lx = (e.clientX - rect.left) * (STORY_W / rect.width);
    const ly = (e.clientY - rect.top) * (STORY_H / rect.height);

    const hit = hitTestExtraAt(lx, ly);
    e.currentTarget.setPointerCapture(e.pointerId);

    if (hit) {
      setSelectedExtraId(hit.id);
      setActiveTab('extra');
      dragRef.current = {
        mode: 'extra',
        pointerId: e.pointerId,
        layerId: hit.id,
        startClientX: e.clientX,
        startClientY: e.clientY,
        origX: hit.x,
        origY: hit.y,
      };
    } else {
      setSelectedExtraId(null);
      if (bgAsset) {
        const clamped = clampBgPan(bgPanX, bgPanY, bgZoom, bgAsset);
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

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;

    const dx = (e.clientX - drag.startClientX) * (STORY_W / rect.width);
    const dy = (e.clientY - drag.startClientY) * (STORY_H / rect.height);

    if (drag.mode === 'extra') {
      let nx = drag.origX + dx;
      let ny = drag.origY + dy;
      const snapX = Math.abs(nx - STORY_W / 2) <= 14;
      const snapY = Math.abs(ny - STORY_H / 2) <= 14;
      if (snapX) nx = STORY_W / 2;
      if (snapY) ny = STORY_H / 2;
      setSnapGuideX(snapX);
      setSnapGuideY(snapY);

      nx = Math.max(30, Math.min(STORY_W - 30, nx));
      ny = Math.max(40, Math.min(STORY_H - 40, ny));

      setExtraLayers((prev) =>
        prev.map((l) =>
          l.id === drag.layerId ? { ...l, x: Math.round(nx), y: Math.round(ny) } : l
        )
      );
    } else if (drag.mode === 'bg') {
      const clamped = clampBgPan(drag.origPanX + dx, drag.origPanY + dy, bgZoom, bgAsset);
      setBgPanX(clamped.panX);
      setBgPanY(clamped.panY);
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLDivElement>) => {
    if (dragRef.current?.pointerId === e.pointerId) {
      dragRef.current = null;
      setSnapGuideX(false);
      setSnapGuideY(false);
    }
  };

  const handleDownloadStory = async () => {
    setIsExporting(true);
    try {
      await ensureFontReadyForCanvas(
        qStyle.fontFamily,
        qStyle.fontWeight,
        qStyle.preferredFontSize
      );
      await ensureLayersFontsLoaded(extraLayers);

      const offscreen = document.createElement('canvas');
      offscreen.width = STORY_W;
      offscreen.height = STORY_H;
      const ctx = offscreen.getContext('2d');
      if (!ctx) throw new Error('Story Export Canvas oluşturulamadı.');

      // Clean export render — Safe Zone overlay is DOM-only and NEVER drawn here!
      renderStoryScene(ctx, true);

      const blob = await canvasToBlobAsync(offscreen, exportFormat, jpegQuality);
      const ext = exportFormat === 'jpeg' ? 'jpg' : 'png';
      const base = bgAsset ? stripExtension(bgAsset.name) : 'instagram_story';
      triggerBlobDownload(blob, `${base}_story_1080x1920.${ext}`);
    } finally {
      setIsExporting(false);
    }
  };

  // Per-layer Instagram conflict analysis (DOM/preview-only, never exported).
  const overlapInfos = useMemo<LayerOverlapInfo[]>(() => {
    const out: LayerOverlapInfo[] = [];
    extraLayers.forEach((l, index) => {
      if (!l.text.trim()) return;
      const b = measureTextLayerBounds(l);
      const reasons: OverlapReason[] = [];
      if (b.y < IG_TOP_DANGER_Y) reasons.push('top');
      if (b.y + b.height > IG_BOTTOM_DANGER_Y) reasons.push('bottom');
      if (
        b.x < IG_STICKER_ZONE.x + IG_STICKER_ZONE.w &&
        b.x + b.width > IG_STICKER_ZONE.x &&
        b.y < IG_STICKER_ZONE.y + IG_STICKER_ZONE.h &&
        b.y + b.height > IG_STICKER_ZONE.y
      ) {
        reasons.push('sticker');
      }
      if (reasons.length > 0) {
        out.push({
          layerId: l.id,
          index,
          reasons,
          box: { x: b.x, y: b.y, width: b.width, height: b.height },
        });
      }
    });
    return out;
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [extraLayers, fontTick]);

  const overlapByLayerId = useMemo(() => {
    const m = new Map<string, LayerOverlapInfo>();
    for (const info of overlapInfos) m.set(info.layerId, info);
    return m;
  }, [overlapInfos]);

  const hasSafeZoneOverlapWarning = overlapInfos.length > 0;

  const selectedBounds = useMemo(() => {
    if (!selectedExtraLayer) return null;
    const b = measureTextLayerBounds(selectedExtraLayer);
    return { x: b.x, y: b.y, width: b.width, height: b.height };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedExtraLayer, fontTick]);

  const removeExtraLayer = useCallback((id: string) => {
    setExtraLayers((prev) => prev.filter((x) => x.id !== id));
    setSelectedExtraId((cur) => (cur === id ? null : cur));
  }, []);

  // Keyboard ergonomics: arrows nudge (2px / Shift 10px), Delete/Backspace remove,
  // Escape deselects — only while no text field / select / slider has focus.
  useEffect(() => {
    if (!selectedExtraId) return;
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
        setExtraLayers((prev) =>
          prev.map((l) =>
            l.id === selectedExtraId
              ? {
                  ...l,
                  x: Math.max(30, Math.min(STORY_W - 30, l.x + dx)),
                  y: Math.max(40, Math.min(STORY_H - 40, l.y + dy)),
                }
              : l
          )
        );
      } else if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        removeExtraLayer(selectedExtraId);
      } else if (e.key === 'Escape') {
        setSelectedExtraId(null);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [selectedExtraId, removeExtraLayer]);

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
        const f = e.dataTransfer.files?.[0];
        if (f && isSupportedImageFile(f)) {
          void loadBackgroundFile(f);
        }
      }}
    >
      {/* Left/Center 1080x1920 Story Stage */}
      <div className="flex-1 min-w-0 min-h-[320px] lg:min-h-0 flex flex-col bg-zinc-950">
        {/* Top Stage Controls */}
        <div className="h-11 px-4 border-b border-zinc-800/80 flex items-center justify-between gap-2 text-xs bg-zinc-900/40 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <span className="px-2 py-0.5 rounded bg-indigo-500/15 text-indigo-300 border border-indigo-500/30 font-mono text-[11px]">
              1080 × 1920 (9:16 Story)
            </span>
            <span className="text-zinc-400 hidden md:inline truncate">
              Şablon: <strong className="text-zinc-200">{currentTemplate.name}</strong>
            </span>
            {hasSafeZoneOverlapWarning && (
              <button
                type="button"
                onClick={() => {
                  const first = overlapInfos[0];
                  if (first) {
                    setSelectedExtraId(first.layerId);
                    setActiveTab('extra');
                  }
                }}
                title="Çakışan ek metni seç"
                className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-amber-500/15 text-amber-300 border border-amber-500/35 text-[11px] truncate hover:bg-amber-500/25 transition"
              >
                <TriangleAlert className="w-3 h-3 shrink-0" />
                <span className="truncate">
                  {OVERLAP_BADGE_TEXT}
                  {overlapInfos.length > 1 ? ` (${overlapInfos.length})` : ''}
                </span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setShowSafeZone((s) => !s)}
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md border text-[11px] font-medium transition ${
                showSafeZone
                  ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                  : 'bg-zinc-900 text-zinc-400 border-zinc-800 hover:text-zinc-200'
              }`}
            >
              {showSafeZone ? (
                <Eye className="w-3.5 h-3.5" />
              ) : (
                <EyeOff className="w-3.5 h-3.5" />
              )}
              <span className="hidden sm:inline">Instagram Şık/Anket Alanı Rehberi</span>
              <span className="sm:hidden">Rehber</span>
            </button>

            <button
              type="button"
              onClick={() => bgInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium transition"
            >
              <Upload className="w-3.5 h-3.5" />
              {bgAsset ? 'Arka Plan Değiştir' : 'Fotoğraf Yükle'}
            </button>
            <input
              ref={bgInputRef}
              type="file"
              accept={IMAGE_ACCEPT_ATTR}
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = '';
                if (f) void loadBackgroundFile(f);
              }}
            />
          </div>
        </div>

        {/* 9:16 Story Canvas Viewport */}
        <div
          className={`flex-1 min-h-0 flex items-center justify-center p-4 sm:p-6 bg-checkerboard relative overflow-hidden ${
            isDraggingOver ? 'ring-2 ring-inset ring-indigo-500' : ''
          }`}
        >
          <div
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
            style={{
              aspectRatio: '1080 / 1920',
              height: '100%',
              maxHeight: '100%',
              maxWidth: '100%',
            }}
            className="relative shadow-2xl shadow-black/80 ring-1 ring-zinc-700/80 touch-none cursor-grab active:cursor-grabbing"
          >
            <canvas
              ref={canvasRef}
              className="w-full h-full block object-contain pointer-events-none"
            />

            {/* PURE DOM SAFE-ZONE & SNAP OVERLAY — 100% physically separate from exported Canvas! */}
            <div className="absolute inset-0 pointer-events-none overflow-hidden">
              {snapGuideX && (
                <div className="absolute left-1/2 top-0 bottom-0 w-0.5 -translate-x-1/2 bg-cyan-400" />
              )}
              {snapGuideY && (
                <div className="absolute top-1/2 left-0 right-0 h-0.5 -translate-y-1/2 bg-cyan-400" />
              )}

              {/* Selected layer outline (DOM-only) */}
              {selectedBounds && (
                <div
                  style={{
                    left: `${(selectedBounds.x / STORY_W) * 100}%`,
                    top: `${(selectedBounds.y / STORY_H) * 100}%`,
                    width: `${(selectedBounds.width / STORY_W) * 100}%`,
                    height: `${(selectedBounds.height / STORY_H) * 100}%`,
                  }}
                  className="absolute rounded-sm border border-cyan-300/90 shadow-[0_0_0_1px_rgba(9,9,11,0.55)]"
                />
              )}

              {/* Instagram conflict warnings per free-text layer (DOM-only, never exported) */}
              {overlapInfos.map((info) => {
                const nearTop = info.box.y < 120;
                const label = info.reasons.map((r) => OVERLAP_REASON_LABEL[r]).join(' + ');
                return (
                  <React.Fragment key={info.layerId}>
                    <div
                      style={{
                        left: `${(info.box.x / STORY_W) * 100}%`,
                        top: `${(info.box.y / STORY_H) * 100}%`,
                        width: `${(info.box.width / STORY_W) * 100}%`,
                        height: `${(info.box.height / STORY_H) * 100}%`,
                      }}
                      className="absolute rounded-sm border-2 border-dashed border-amber-400 bg-amber-400/10"
                    />
                    {/* Badge is centered on the canvas so it never gets clipped at the edges */}
                    <div
                      style={{
                        left: '50%',
                        top: `${(((nearTop ? info.box.y + info.box.height : info.box.y)) / STORY_H) * 100}%`,
                        transform: nearTop
                          ? 'translate(-50%, 4px)'
                          : 'translate(-50%, calc(-100% - 4px))',
                      }}
                      className="absolute w-max max-w-[92%] flex items-center gap-1 rounded-md bg-amber-500 text-zinc-950 px-2 py-1 text-[10px] font-semibold shadow-lg shadow-black/50"
                      title={label}
                    >
                      <TriangleAlert className="w-3 h-3 shrink-0" />
                      <span>
                        #{info.index + 1} {OVERLAP_BADGE_TEXT}
                      </span>
                    </div>
                  </React.Fragment>
                );
              })}

              {showSafeZone && (
                <>
                  {/* Top Instagram Story Header UI Safe Area (~220px / 1920 = 11.45%) */}
                  <div
                    style={{ top: 0, left: 0, right: 0, height: '11.45%' }}
                    className="absolute bg-amber-500/10 border-b border-dashed border-amber-400/50 flex items-center justify-center px-2"
                  >
                    <span className="text-[10px] font-medium text-amber-200/90 bg-zinc-950/75 px-2 py-0.5 rounded">
                      Instagram Üst Profil Çubuğu Alanı (Sadece Önizleme)
                    </span>
                  </div>

                  {/* Lower-Center Interactive Sticker / Quiz / Poll Safe Zone (x:130..950, y:1020..1560) */}
                  <div
                    style={{
                      left: `${(130 / STORY_W) * 100}%`,
                      top: `${(1020 / STORY_H) * 100}%`,
                      width: `${(820 / STORY_W) * 100}%`,
                      height: `${(540 / STORY_H) * 100}%`,
                    }}
                    className="absolute rounded-2xl border-2 border-dashed border-emerald-400/80 bg-emerald-500/10 flex flex-col items-center justify-center p-3 text-center"
                  >
                    <span className="text-[11px] font-semibold text-emerald-200 bg-zinc-950/85 px-2.5 py-1 rounded-md border border-emerald-500/30 mb-1">
                      Instagram Şık / Anket / Soru Çıkartması Boş Alanı
                    </span>
                    <span className="text-[10px] text-emerald-100/85 bg-zinc-950/70 px-2 py-0.5 rounded">
                      Bu rehber sadece tasarım kolaylığı içindir; PNG/JPG indirirken asla çizilmez.
                    </span>
                  </div>

                  {/* Bottom Instagram Reply Bar Safe Area (~220px / 1920 = 11.45%) */}
                  <div
                    style={{ bottom: 0, left: 0, right: 0, height: '11.45%' }}
                    className="absolute bg-amber-500/10 border-t border-dashed border-amber-400/50 flex items-center justify-center px-2"
                  >
                    <span className="text-[10px] font-medium text-amber-200/90 bg-zinc-950/75 px-2 py-0.5 rounded">
                      Instagram Alt Yanıt Çubuğu Alanı (Sadece Önizleme)
                    </span>
                  </div>
                </>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* Right Control Panel */}
      <aside className="w-full lg:w-[360px] xl:w-[400px] max-h-[46vh] lg:max-h-none shrink-0 border-t lg:border-t-0 lg:border-l border-zinc-800/90 bg-zinc-900/95 flex flex-col min-h-0">
        {/* Sub-Tabs */}
        <div className="grid grid-cols-3 p-2 gap-1 border-b border-zinc-800/90 bg-zinc-950/50 shrink-0">
          <button
            type="button"
            onClick={() => setActiveTab('question')}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold transition ${
              activeTab === 'question'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/60'
            }`}
          >
            <MessageSquareQuote className="w-3.5 h-3.5" />
            Soru & Metin
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('templates')}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold transition ${
              activeTab === 'templates'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/60'
            }`}
          >
            <LayoutTemplate className="w-3.5 h-3.5" />
            Şablonlar (6)
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('extra')}
            className={`flex items-center justify-center gap-1.5 py-2 rounded-lg text-xs font-semibold transition ${
              activeTab === 'extra'
                ? 'bg-indigo-600 text-white'
                : 'text-zinc-400 hover:text-zinc-200 hover:bg-zinc-800/60'
            }`}
          >
            <Type className="w-3.5 h-3.5" />
            Ek Metin ({extraLayers.length})
          </button>
        </div>

        {/* Scrollable Inspector */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {/* Always-Accessible Automatic Question Box at Top of 'question' Tab */}
          {activeTab === 'question' && (
            <div className="space-y-4">
              {/* Primary Fixed Question Input */}
              <div className="p-3 rounded-xl bg-indigo-950/25 border border-indigo-500/35 space-y-2.5">
                <div className="flex items-center justify-between gap-2">
                  <label
                    htmlFor="story-question-input"
                    className="text-xs font-semibold text-indigo-200"
                  >
                    Soru / Ana Metin (Otomatik Yerleşim)
                  </label>
                  <span
                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded whitespace-nowrap ${
                      questionTruncated
                        ? 'text-amber-200 bg-amber-500/20'
                        : 'text-indigo-300 bg-indigo-500/15'
                    }`}
                  >
                    {autoFitStats.lines.length > 0
                      ? `${autoFitStats.fontSize}px • ${autoFitStats.lines.length} Satır`
                      : 'Boş'}
                  </span>
                </div>

                <textarea
                  id="story-question-input"
                  rows={3}
                  value={questionText}
                  onChange={(e) => setQuestionText(e.target.value)}
                  placeholder="Sorunuzu veya ana Story başlığınızı buraya yazın; sabit soru alanına taşmadan otomatik yerleşir..."
                  className="w-full rounded-lg bg-zinc-950 border border-zinc-700/90 p-2.5 text-xs text-zinc-100 focus:outline-none focus:border-indigo-400 resize-y"
                />

                <div className="flex items-center justify-between gap-2 text-[10px] min-h-[16px]">
                  {questionTruncated ? (
                    <span className="inline-flex items-center gap-1 text-amber-300">
                      <TriangleAlert className="w-3 h-3 shrink-0" />
                      Metin çok uzun: en küçük boyutta bile sığmadı, sonu “…” ile kısaltıldı.
                    </span>
                  ) : autoFitShrunk ? (
                    <span className="text-indigo-300/90">
                      Sığması için {qStyle.preferredFontSize}px → {autoFitStats.fontSize}px
                      otomatik küçültüldü.
                    </span>
                  ) : (
                    <span className="text-zinc-500">Canlı: yazdıkça Story kartına anında yansır.</span>
                  )}
                  <span className="font-mono text-zinc-500 shrink-0">
                    {questionText.length} karakter
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <label className="text-[11px] text-zinc-400 whitespace-nowrap">
                    Üst Etiket:
                  </label>
                  <input
                    type="text"
                    value={qStyle.badgeText}
                    onChange={(e) =>
                      setQStyle((prev) => ({ ...prev, badgeText: e.target.value }))
                    }
                    placeholder="Örn: GÜNÜN SORUSU (Boş bırakılabilir)"
                    className="flex-1 rounded-lg bg-zinc-950 border border-zinc-800 px-2.5 py-1 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
                  />
                </div>
              </div>

              {/* Safe-Zone Quick Checkbox */}
              <label className="flex items-center justify-between gap-2 p-2.5 rounded-xl bg-zinc-950/80 border border-zinc-800 cursor-pointer">
                <div>
                  <div className="text-xs font-medium text-zinc-200">
                    Instagram Şık/Anket Alanı Rehberini Göster
                  </div>
                  <div className="text-[10px] text-zinc-400">
                    Sadece editörde görünür, indirilen PNG/JPG'ye kesinlikle eklenmez
                  </div>
                </div>
                <input
                  type="checkbox"
                  checked={showSafeZone}
                  onChange={(e) => setShowSafeZone(e.target.checked)}
                  className="w-4 h-4 accent-emerald-500 rounded"
                />
              </label>

              {/* External & Built-in Font Picker */}
              <FontManagerControl
                selectedFamily={qStyle.fontFamily}
                onSelectFamily={(fam) =>
                  setQStyle((prev) => ({ ...prev, fontFamily: fam }))
                }
                onFontsUpdated={handleFontsUpdated}
              />

              {/* Weight & Alignment */}
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="block text-[11px] text-zinc-400 mb-1">
                    Yazı Kalınlığı
                  </label>
                  <select
                    value={qStyle.fontWeight}
                    onChange={(e) =>
                      setQStyle((prev) => ({
                        ...prev,
                        fontWeight: Number(e.target.value) as FontWeightValue,
                      }))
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
                    Metin Hizalama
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
                          onClick={() =>
                            setQStyle((prev) => ({ ...prev, align: al.id }))
                          }
                          className={`py-1 rounded flex items-center justify-center ${
                            qStyle.align === al.id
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

              {/* Max Font Size & Card Vertical Offset */}
              <div className="grid grid-cols-2 gap-3">
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-300">Hedef Boyut</span>
                    <span className="font-mono text-zinc-400">
                      {qStyle.preferredFontSize}px
                    </span>
                  </div>
                  <input
                    type="range"
                    min={28}
                    max={92}
                    title="Çift tıkla: sıfırla (52px)"
                    onDoubleClick={() =>
                      setQStyle((prev) => ({ ...prev, preferredFontSize: 52 }))
                    }
                    value={qStyle.preferredFontSize}
                    onChange={(e) =>
                      setQStyle((prev) => ({
                        ...prev,
                        preferredFontSize: Number(e.target.value),
                      }))
                    }
                    className="w-full"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-300">Dikey Konum</span>
                    <span className="font-mono text-zinc-400">{qStyle.yOffset}px</span>
                  </div>
                  <input
                    type="range"
                    min={-40}
                    max={180}
                    title="Çift tıkla: sıfırla (0px)"
                    onDoubleClick={() => setQStyle((prev) => ({ ...prev, yOffset: 0 }))}
                    value={qStyle.yOffset}
                    onChange={(e) =>
                      setQStyle((prev) => ({
                        ...prev,
                        yOffset: Number(e.target.value),
                      }))
                    }
                    className="w-full"
                  />
                </div>
              </div>

              {/* Colors: Text, Card, Accent */}
              <div className="grid grid-cols-3 gap-2">
                <div className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 flex items-center justify-between">
                  <span className="text-[11px] text-zinc-300">Yazı</span>
                  <input
                    type="color"
                    value={qStyle.textColor}
                    onChange={(e) =>
                      setQStyle((prev) => ({ ...prev, textColor: e.target.value }))
                    }
                    className="w-6 h-5 bg-transparent border-0 cursor-pointer"
                  />
                </div>
                <div className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 flex items-center justify-between">
                  <span className="text-[11px] text-zinc-300">Kart</span>
                  <input
                    type="color"
                    value={qStyle.cardColor}
                    onChange={(e) =>
                      setQStyle((prev) => ({ ...prev, cardColor: e.target.value }))
                    }
                    className="w-6 h-5 bg-transparent border-0 cursor-pointer"
                  />
                </div>
                <div className="p-2 rounded-lg bg-zinc-950 border border-zinc-800 flex items-center justify-between">
                  <span className="text-[11px] text-zinc-300">Vurgu</span>
                  <input
                    type="color"
                    value={qStyle.accentColor}
                    onChange={(e) =>
                      setQStyle((prev) => ({ ...prev, accentColor: e.target.value }))
                    }
                    className="w-6 h-5 bg-transparent border-0 cursor-pointer"
                  />
                </div>
              </div>

              {/* Card Opacity & Stroke & Shadow */}
              <div className="p-2.5 rounded-xl bg-zinc-950/70 border border-zinc-800 space-y-2.5">
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-400">Kart Saydamlığı</span>
                    <span className="font-mono text-zinc-300">
                      %{Math.round(qStyle.cardOpacity * 100)}
                    </span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={1}
                    step={0.02}
                    title="Çift tıkla: şablon varsayılanı"
                    onDoubleClick={() =>
                      setQStyle((prev) => ({
                        ...prev,
                        cardOpacity: currentTemplate.defaultCardOpacity,
                      }))
                    }
                    value={qStyle.cardOpacity}
                    onChange={(e) =>
                      setQStyle((prev) => ({
                        ...prev,
                        cardOpacity: Number(e.target.value),
                      }))
                    }
                    className="w-full"
                  />
                </div>

                <div className="grid grid-cols-2 gap-3 pt-1 border-t border-zinc-800/70">
                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-zinc-400">Kontur ({qStyle.strokeWidth}px)</span>
                      <input
                        type="color"
                        value={qStyle.strokeColor}
                        onChange={(e) =>
                          setQStyle((prev) => ({
                            ...prev,
                            strokeColor: e.target.value,
                          }))
                        }
                        className="w-5 h-4 bg-transparent border-0"
                      />
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={16}
                      step={0.5}
                      title="Çift tıkla: şablon varsayılanı"
                      onDoubleClick={() =>
                        setQStyle((prev) => ({
                          ...prev,
                          strokeWidth: currentTemplate.defaultStrokeWidth,
                        }))
                      }
                      value={qStyle.strokeWidth}
                      onChange={(e) =>
                        setQStyle((prev) => ({
                          ...prev,
                          strokeWidth: Number(e.target.value),
                        }))
                      }
                      className="w-full"
                    />
                  </div>

                  <div className="space-y-1">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="text-zinc-400">Gölge ({qStyle.shadowBlur}px)</span>
                      <input
                        type="color"
                        value={qStyle.shadowColor}
                        onChange={(e) =>
                          setQStyle((prev) => ({
                            ...prev,
                            shadowColor: e.target.value,
                          }))
                        }
                        className="w-5 h-4 bg-transparent border-0"
                      />
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={32}
                      title="Çift tıkla: sıfırla"
                      onDoubleClick={() => setQStyle((prev) => ({ ...prev, shadowBlur: 0 }))}
                      value={qStyle.shadowBlur}
                      onChange={(e) =>
                        setQStyle((prev) => ({
                          ...prev,
                          shadowBlur: Number(e.target.value),
                        }))
                      }
                      className="w-full"
                    />
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Templates & Background Framing Tab */}
          {activeTab === 'templates' && (
            <div className="space-y-4">
              <div className="space-y-2">
                <h3 className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Hazır Story & Soru Şablonları
                </h3>
                <div className="grid grid-cols-1 gap-2">
                  {STORY_TEMPLATES.map((tpl) => {
                    const active = tpl.id === templateId;
                    return (
                      <button
                        key={tpl.id}
                        type="button"
                        onClick={() => selectTemplate(tpl)}
                        aria-pressed={active}
                        className={`p-2.5 rounded-xl border text-left transition flex items-center gap-3 ${
                          active
                            ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100 ring-1 ring-indigo-500/40'
                            : 'bg-zinc-950/70 border-zinc-800 text-zinc-300 hover:border-zinc-600 hover:bg-zinc-900'
                        }`}
                      >
                        {/* Mini 9:16 thumbnail of the card position + colors */}
                        <div className="relative w-8 h-14 shrink-0 rounded-md bg-zinc-800 overflow-hidden border border-zinc-700">
                          <div
                            className="absolute"
                            style={{
                              left: `${(tpl.cardBox.x / STORY_W) * 100}%`,
                              top: `${(tpl.cardBox.y / STORY_H) * 100}%`,
                              width: `${(tpl.cardBox.w / STORY_W) * 100}%`,
                              height: `${(tpl.cardBox.h / STORY_H) * 100}%`,
                              backgroundColor: tpl.defaultCardColor,
                              opacity: Math.max(0.55, tpl.defaultCardOpacity),
                              borderTop: `2px solid ${tpl.defaultAccentColor}`,
                              borderRadius: 2,
                            }}
                          />
                        </div>
                        <div className="min-w-0 flex-1">
                          <div className="text-xs font-semibold truncate">{tpl.name}</div>
                          <div className="text-[11px] text-zinc-400 truncate">{tpl.subtitle}</div>
                        </div>
                        {active && <Check className="w-4 h-4 text-indigo-300 shrink-0" />}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Optional Custom Transparent PNG Frame */}
              <div className="p-3 rounded-xl bg-zinc-950/70 border border-zinc-800 space-y-2">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-zinc-200 flex items-center gap-1.5">
                    <Frame className="w-3.5 h-3.5 text-indigo-400" />
                    Özel Şablon Çerçevesi (PNG)
                  </span>
                  {customFrameAsset && (
                    <button
                      type="button"
                      onClick={() => {
                        customFrameAsset.dispose();
                        setCustomFrameAsset(null);
                      }}
                      className="text-[11px] text-rose-400 hover:text-rose-300"
                    >
                      Çerçeveyi Kaldır
                    </button>
                  )}
                </div>
                <p className="text-[11px] text-zinc-400">
                  Kendi kurumsal şeffaf PNG Story çerçevenizi yükleyerek şablonun üzerine ekleyebilirsiniz.
                </p>
                <button
                  type="button"
                  onClick={() => frameInputRef.current?.click()}
                  className="w-full py-1.5 px-3 rounded-lg bg-zinc-800 hover:bg-zinc-700 border border-zinc-700 text-xs text-zinc-200 transition"
                >
                  {customFrameAsset
                    ? `Yüklü: ${customFrameAsset.name}`
                    : 'Şeffaf PNG Çerçeve Seç'}
                </button>
                <input
                  ref={frameInputRef}
                  type="file"
                  accept="image/png,image/webp"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    e.target.value = '';
                    if (f) void loadCustomFrameFile(f);
                  }}
                />
              </div>

              {/* Background Photo Zoom & Darken */}
              <div className="p-3 rounded-xl bg-zinc-950/70 border border-zinc-800 space-y-3">
                <h4 className="text-xs font-medium text-zinc-200 flex items-center gap-1.5">
                  <ZoomIn className="w-3.5 h-3.5 text-indigo-400" />
                  Arka Plan Kadraj & Kontrast
                </h4>
                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-400">Arka Plan Yakınlaştırma</span>
                    <span className="font-mono text-zinc-300">{bgZoom.toFixed(2)}x</span>
                  </div>
                  <input
                    type="range"
                    min={1}
                    max={3}
                    step={0.02}
                    disabled={!bgAsset}
                    title="Çift tıkla: sıfırla (1.00x)"
                    onDoubleClick={() => {
                      setBgZoom(1);
                      setBgPanX(0);
                      setBgPanY(0);
                    }}
                    value={bgZoom}
                    onChange={(e) => setBgZoom(Number(e.target.value))}
                    className="w-full"
                  />
                </div>

                <div className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="text-zinc-400">Arka Plan Karartma</span>
                    <span className="font-mono text-zinc-300">%{bgDarken}</span>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={75}
                    title="Çift tıkla: sıfırla (%12)"
                    onDoubleClick={() => setBgDarken(12)}
                    value={bgDarken}
                    onChange={(e) => setBgDarken(Number(e.target.value))}
                    className="w-full"
                  />
                </div>
              </div>
            </div>
          )}

          {/* Extra Free Text Layers Tab */}
          {activeTab === 'extra' && (
            <div className="space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-zinc-400">
                  Serbest Metin Katmanları
                </span>
                <button
                  type="button"
                  onClick={handleAddExtraLayer}
                  className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white text-[11px] font-medium"
                >
                  <Plus className="w-3.5 h-3.5" />
                  Ek Metin Ekle
                </button>
              </div>

              {extraLayers.length === 0 ? (
                <div className="rounded-xl border border-dashed border-zinc-800 p-4 text-center text-xs text-zinc-400">
                  Sabit soru alanına ek olarak Story üzerinde istediğiniz yere sürükleyebileceğiniz serbest metin ekleyebilirsiniz.
                </div>
              ) : (
                <div className="space-y-1.5">
                  {extraLayers.map((l, i) => {
                    const overlap = overlapByLayerId.get(l.id);
                    return (
                      <div
                        key={l.id}
                        role="button"
                        tabIndex={0}
                        onClick={() => setSelectedExtraId(l.id)}
                        onKeyDown={(e) => {
                          if (e.target !== e.currentTarget) return;
                          if (e.key === 'Enter' || e.key === ' ') {
                            e.preventDefault();
                            setSelectedExtraId(l.id);
                          }
                        }}
                        className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg border cursor-pointer text-xs transition ${
                          l.id === selectedExtraId
                            ? 'bg-indigo-600/20 border-indigo-500 text-zinc-100'
                            : 'bg-zinc-950 border-zinc-800 text-zinc-300 hover:border-zinc-600'
                        }`}
                      >
                        <span className="truncate">
                          #{i + 1} {l.text || '(Boş)'}
                        </span>
                        <span className="flex items-center gap-1.5 shrink-0">
                          {overlap && (
                            <span
                              title={`${OVERLAP_BADGE_TEXT}: ${overlap.reasons
                                .map((r) => OVERLAP_REASON_LABEL[r])
                                .join(', ')}`}
                              className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/20 text-amber-300 border border-amber-500/40 text-[10px] font-medium"
                            >
                              <TriangleAlert className="w-3 h-3" />
                              Çakışma
                            </span>
                          )}
                          <button
                            type="button"
                            title="Katmanı sil (Delete)"
                            aria-label={`Ek metin #${i + 1} sil`}
                            onClick={(e) => {
                              e.stopPropagation();
                              removeExtraLayer(l.id);
                            }}
                            className="text-zinc-500 hover:text-rose-400"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        </span>
                      </div>
                    );
                  })}
                </div>
              )}

              {extraLayers.length > 0 && (
                <p className="flex items-start gap-1.5 text-[10px] leading-snug text-zinc-500">
                  <Keyboard className="w-3 h-3 mt-px shrink-0" />
                  Seçili metin: ok tuşları 2px, Shift + ok 10px kaydırır · Delete siler · Esc seçimi
                  kaldırır (yazı alanı odaklıyken devre dışı).
                </p>
              )}

              {selectedExtraLayer && overlapByLayerId.get(selectedExtraLayer.id) && (
                <div
                  role="alert"
                  className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 p-2.5 text-[11px] text-amber-200"
                >
                  <TriangleAlert className="w-4 h-4 shrink-0 text-amber-300" />
                  <div className="space-y-0.5">
                    <div className="font-semibold">{OVERLAP_BADGE_TEXT}</div>
                    <div className="text-amber-200/80">
                      {(overlapByLayerId.get(selectedExtraLayer.id)?.reasons ?? [])
                        .map((r) => OVERLAP_REASON_LABEL[r])
                        .join(' · ')}
                      . Uyarı yalnızca editörde görünür, indirilen görsele eklenmez.
                    </div>
                  </div>
                </div>
              )}

              {selectedExtraLayer && (
                <div className="space-y-3 pt-3 border-t border-zinc-800">
                  <textarea
                    rows={2}
                    value={selectedExtraLayer.text}
                    onChange={(e) => updateSelectedExtra({ text: e.target.value })}
                    className="w-full rounded-lg bg-zinc-950 border border-zinc-800 p-2 text-xs text-zinc-100"
                  />

                  <FontManagerControl
                    selectedFamily={selectedExtraLayer.fontFamily}
                    onSelectFamily={(fam) => updateSelectedExtra({ fontFamily: fam })}
                    onFontsUpdated={handleFontsUpdated}
                  />

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <span className="text-[11px] text-zinc-400 block mb-1">
                        Boyut ({selectedExtraLayer.fontSize}px)
                      </span>
                      <input
                        type="range"
                        min={20}
                        max={140}
                        title="Çift tıkla: sıfırla (42px)"
                        onDoubleClick={() => updateSelectedExtra({ fontSize: 42 })}
                        value={selectedExtraLayer.fontSize}
                        onChange={(e) =>
                          updateSelectedExtra({ fontSize: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </div>
                    <div className="flex items-center justify-between bg-zinc-950 px-2.5 py-1.5 rounded-lg border border-zinc-800">
                      <span className="text-xs text-zinc-300">Renk</span>
                      <input
                        type="color"
                        value={selectedExtraLayer.color}
                        onChange={(e) => updateSelectedExtra({ color: e.target.value })}
                        className="w-6 h-5 bg-transparent border-0"
                      />
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-2">
                    <div>
                      <span className="text-[11px] text-zinc-400 block mb-1">
                        Kontur ({selectedExtraLayer.strokeWidth}px)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={18}
                        step={0.5}
                        title="Çift tıkla: sıfırla (2px)"
                        onDoubleClick={() => updateSelectedExtra({ strokeWidth: 2 })}
                        value={selectedExtraLayer.strokeWidth}
                        onChange={(e) =>
                          updateSelectedExtra({ strokeWidth: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </div>
                    <div>
                      <span className="text-[11px] text-zinc-400 block mb-1">
                        Gölge ({selectedExtraLayer.shadowBlur}px)
                      </span>
                      <input
                        type="range"
                        min={0}
                        max={30}
                        title="Çift tıkla: sıfırla (10px)"
                        onDoubleClick={() => updateSelectedExtra({ shadowBlur: 10 })}
                        value={selectedExtraLayer.shadowBlur}
                        onChange={(e) =>
                          updateSelectedExtra({ shadowBlur: Number(e.target.value) })
                        }
                        className="w-full"
                      />
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Sticky Export Bar */}
        <div className="p-3 border-t border-zinc-800/90 bg-zinc-950/90 space-y-2 shrink-0">
          <div className="flex items-center justify-between">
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
                PNG (Kayıpsız)
              </button>
            </div>
            <span className="text-[11px] text-zinc-500">Tam 1080×1920 Çıktı</span>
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
            onClick={handleDownloadStory}
            className="w-full flex items-center justify-center gap-2 py-2.5 px-4 rounded-xl bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 text-white text-xs font-semibold shadow-sm shadow-indigo-600/25 transition"
          >
            <Download className="w-4 h-4" />
            {isExporting ? 'Story Hazırlanıyor...' : 'Story Görselini İndir (1080×1920)'}
          </button>
        </div>
      </aside>
    </div>
  );
};
