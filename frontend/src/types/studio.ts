export type ModuleId = 'crop' | 'enhance' | 'post' | 'story';

export type ExportFormat = 'png' | 'jpeg';

export interface TransferredAsset {
  id: string;
  file: File;
  files?: File[];
  name: string;
  sourceModule: ModuleId;
  timestamp: number;
}

export interface BackendHealth {
  online: boolean;
  checking: boolean;
  engine: string;
  modelsLoaded: string[];
}

export type FontWeightValue = 400 | 500 | 600 | 700 | 800 | 900;

export interface CustomFontItem {
  id: string;
  displayName: string;
  familyId: string;
  fileName: string;
  createdAt: number;
}

export interface FontOption {
  id: string;
  label: string;
  familyExpr: string;
  isCustom?: boolean;
}

export interface ColorAdjustments {
  brightness: number; // -100 .. 100
  contrast: number;   // -100 .. 100
  saturation: number; // -100 .. 100
  warmth: number;     // -100 .. 100
  vignette: number;   // 0 .. 100
  darken: number;     // 0 .. 80
}

export const DEFAULT_COLOR_ADJUSTMENTS: ColorAdjustments = {
  brightness: 0,
  contrast: 0,
  saturation: 0,
  warmth: 0,
  vignette: 0,
  darken: 0,
};

export interface TextLayer {
  id: string;
  text: string;
  x: number; // Logical canvas X
  y: number; // Logical canvas Y
  maxWidth: number; // Logical max wrap width
  fontFamily: string; // CSS font-family expression or custom familyId
  fontSize: number; // Logical px
  fontWeight: FontWeightValue;
  align: 'left' | 'center' | 'right';
  lineHeight: number; // e.g. 1.22
  color: string;
  strokeWidth: number;
  strokeColor: string;
  shadowColor: string;
  shadowBlur: number;
  shadowOffsetX: number;
  shadowOffsetY: number;
  bgEnabled: boolean;
  bgColor: string;
  bgOpacity: number;
  bgPadding: number;
  bgRadius: number;
}
