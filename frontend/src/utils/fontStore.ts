import { CustomFontItem, FontOption, FontWeightValue } from '../types/studio';

const DB_NAME = 'lokal_studyo_fonts_db';
const DB_VERSION = 1;
const STORE_NAME = 'custom_fonts';

interface StoredFontRecord extends CustomFontItem {
  data: ArrayBuffer;
}

export const BUILTIN_FONTS: FontOption[] = [
  { id: 'builtin-inter', label: 'Inter / Modern Stüdyo', familyExpr: 'Inter, "Segoe UI", system-ui, sans-serif' },
  { id: 'builtin-segoe', label: 'Segoe UI (Temiz Sans)', familyExpr: '"Segoe UI", system-ui, sans-serif' },
  { id: 'builtin-arial', label: 'Helvetica / Arial', familyExpr: '"Helvetica Neue", Arial, sans-serif' },
  { id: 'builtin-trebuchet', label: 'Trebuchet MS (Dinamik)', familyExpr: '"Trebuchet MS", sans-serif' },
  { id: 'builtin-verdana', label: 'Verdana (Geniş Okunaklı)', familyExpr: 'Verdana, sans-serif' },
  { id: 'builtin-georgia', label: 'Georgia (Klasik Serif)', familyExpr: 'Georgia, serif' },
  { id: 'builtin-times', label: 'Times New Roman (Editoryal)', familyExpr: '"Times New Roman", Times, serif' },
  { id: 'builtin-impact', label: 'Impact (Güçlü Başlık)', familyExpr: 'Impact, "Arial Black", sans-serif' },
  { id: 'builtin-courier', label: 'Courier New (Daktilo)', familyExpr: '"Courier New", monospace' },
];

let customFontsCache: CustomFontItem[] = [];
let initialized = false;
let initPromise: Promise<CustomFontItem[]> | null = null;
const listeners = new Set<() => void>();

function notifyListeners(): void {
  listeners.forEach((fn) => {
    try {
      fn();
    } catch {
      // ignore listener errors
    }
  });
}

export function escapeFontFamily(family: string): string {
  return family.replace(/\\/g, '\\\\').replace(/"/g, '\\"');
}

export function formatFontFamilyForCss(familyExprOrCustomId: string): string {
  const trimmed = familyExprOrCustomId.trim();
  if (!trimmed) return 'sans-serif';
  // If it already contains commas (built-in font stack), keep as-is
  if (trimmed.includes(',')) {
    return trimmed;
  }
  const unquoted = trimmed.replace(/^["']|["']$/g, '');
  return `"${escapeFontFamily(unquoted)}", "Segoe UI", sans-serif`;
}

export function buildCanvasFontString(
  weight: FontWeightValue | number,
  sizePx: number,
  familyExprOrCustomId: string
): string {
  const safeSize = Math.max(8, Math.round(sizePx * 100) / 100);
  const familyCss = formatFontFamilyForCss(familyExprOrCustomId);
  return `${weight} ${safeSize}px ${familyCss}`;
}

function openDatabase(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') {
      reject(new Error('IndexedDB bu tarayıcıda desteklenmiyor.'));
      return;
    }
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME, { keyPath: 'id' });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error ?? new Error('IndexedDB açılamadı.'));
  });
}

async function registerFontInBrowser(familyId: string, buffer: ArrayBuffer): Promise<void> {
  if (typeof FontFace === 'undefined' || typeof document === 'undefined') return;
  const copy = buffer.slice(0);
  const face = new FontFace(familyId, copy);
  const loadedFace = await face.load();
  document.fonts.add(loadedFace);
  const escaped = escapeFontFamily(familyId);
  await Promise.allSettled([
    document.fonts.load(`400 48px "${escaped}"`),
    document.fonts.load(`700 48px "${escaped}"`),
  ]);
  await document.fonts.ready;
}

export async function ensureFontReadyForCanvas(
  familyExprOrCustomId: string,
  weight: FontWeightValue | number = 700,
  sizePx = 48
): Promise<void> {
  if (typeof document === 'undefined' || !document.fonts) return;
  try {
    const spec = buildCanvasFontString(weight, sizePx, familyExprOrCustomId);
    await document.fonts.load(spec);
    await document.fonts.ready;
  } catch {
    // Fallback gracefully if browser cannot pre-load system font
  }
}

export function initCustomFonts(): Promise<CustomFontItem[]> {
  if (initialized) {
    return Promise.resolve(customFontsCache);
  }
  if (initPromise) {
    return initPromise;
  }

  initPromise = (async () => {
    try {
      const db = await openDatabase();
      const records = await new Promise<StoredFontRecord[]>((resolve, reject) => {
        const tx = db.transaction(STORE_NAME, 'readonly');
        const store = tx.objectStore(STORE_NAME);
        const req = store.getAll();
        req.onsuccess = () => resolve((req.result as StoredFontRecord[]) || []);
        req.onerror = () => reject(req.error);
      });
      db.close();

      const validItems: CustomFontItem[] = [];
      for (const rec of records) {
        try {
          await registerFontInBrowser(rec.familyId, rec.data);
          validItems.push({
            id: rec.id,
            displayName: rec.displayName,
            familyId: rec.familyId,
            fileName: rec.fileName,
            createdAt: rec.createdAt,
          });
        } catch (err) {
          console.warn('Kaydedilmiş harici font yüklenemedi:', rec.fileName, err);
        }
      }

      validItems.sort((a, b) => b.createdAt - a.createdAt);
      customFontsCache = validItems;
      initialized = true;
      notifyListeners();
      return customFontsCache;
    } catch (err) {
      console.warn('IndexedDB font deposu başlatılamadı:', err);
      initialized = true;
      return customFontsCache;
    }
  })();

  return initPromise;
}

export async function uploadCustomFontFile(file: File): Promise<CustomFontItem> {
  const validExt = /\.(ttf|otf|woff|woff2)$/i.test(file.name);
  if (!validExt) {
    throw new Error('Lütfen geçerli bir font dosyası seçin (.ttf, .otf, .woff, .woff2).');
  }

  const buffer = await file.arrayBuffer();
  if (!buffer || buffer.byteLength < 16) {
    throw new Error('Seçilen font dosyası boş veya okunamadı.');
  }

  const rawBase = file.name.replace(/\.(ttf|otf|woff|woff2)$/i, '').trim();
  const displayName = rawBase.replace(/[-_]+/g, ' ').replace(/\s+/g, ' ').trim() || 'Özel Font';
  const slug = rawBase.replace(/[^a-zA-Z0-9]/g, '').slice(0, 24) || 'CustomFont';
  const uniqueSuffix = Math.random().toString(36).slice(2, 8);
  const id = `font_${Date.now()}_${uniqueSuffix}`;
  const familyId = `LSFont_${slug}_${uniqueSuffix}`;

  // First test loading in browser via FontFace API
  await registerFontInBrowser(familyId, buffer);

  const item: CustomFontItem = {
    id,
    displayName,
    familyId,
    fileName: file.name,
    createdAt: Date.now(),
  };

  // Persist to IndexedDB
  try {
    const db = await openDatabase();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      const record: StoredFontRecord = {
        ...item,
        data: buffer,
      };
      store.put(record);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch (err) {
    console.warn('Font IndexedDB içine kaydedilemedi, oturum boyunca aktif kalacak:', err);
  }

  customFontsCache = [item, ...customFontsCache];
  notifyListeners();
  return item;
}

export async function removeCustomFont(id: string): Promise<void> {
  customFontsCache = customFontsCache.filter((f) => f.id !== id);
  try {
    const db = await openDatabase();
    await new Promise<void>((resolve, reject) => {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      tx.objectStore(STORE_NAME).delete(id);
      tx.oncomplete = () => resolve();
      tx.onerror = () => reject(tx.error);
    });
    db.close();
  } catch {
    // ignore
  }
  notifyListeners();
}

export function getAllFontOptions(): FontOption[] {
  const customOptions: FontOption[] = customFontsCache.map((f) => ({
    id: f.id,
    label: `★ ${f.displayName} (Yüklenen)`,
    familyExpr: f.familyId,
    isCustom: true,
  }));
  return [...customOptions, ...BUILTIN_FONTS];
}

export function getCustomFontsSnapshot(): CustomFontItem[] {
  return customFontsCache;
}

export function subscribeFontStore(listener: () => void): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}
