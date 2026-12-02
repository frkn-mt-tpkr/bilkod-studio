import React, { useEffect, useRef, useState } from 'react';
import { Upload, Trash2, CheckCircle2, AlertCircle, Type } from 'lucide-react';
import { CustomFontItem, FontOption } from '../types/studio';
import {
  getAllFontOptions,
  getCustomFontsSnapshot,
  initCustomFonts,
  removeCustomFont,
  subscribeFontStore,
  uploadCustomFontFile,
} from '../utils/fontStore';

interface FontManagerControlProps {
  selectedFamily: string;
  onSelectFamily: (familyExpr: string) => void;
  onFontsUpdated?: () => void;
}

export const FontManagerControl: React.FC<FontManagerControlProps> = ({
  selectedFamily,
  onSelectFamily,
  onFontsUpdated,
}) => {
  const [fontOptions, setFontOptions] = useState<FontOption[]>(() => getAllFontOptions());
  const [customFonts, setCustomFonts] = useState<CustomFontItem[]>(() => getCustomFontsSnapshot());
  const [statusMsg, setStatusMsg] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const [showManageList, setShowManageList] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const onFontsUpdatedRef = useRef(onFontsUpdated);
  onFontsUpdatedRef.current = onFontsUpdated;

  useEffect(() => {
    let active = true;
    initCustomFonts().then(() => {
      if (!active) return;
      const saved = getCustomFontsSnapshot();
      setFontOptions(getAllFontOptions());
      setCustomFonts(saved);
      if (saved.length > 0) {
        onFontsUpdatedRef.current?.();
      }
    });

    const unsub = subscribeFontStore(() => {
      setFontOptions(getAllFontOptions());
      setCustomFonts(getCustomFontsSnapshot());
      onFontsUpdatedRef.current?.();
    });

    return () => {
      active = false;
      unsub();
    };
  }, []);

  const handleUploadChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    e.target.value = '';
    if (files.length === 0) return;

    setStatusMsg(null);
    let lastLoaded: CustomFontItem | null = null;
    const errors: string[] = [];

    for (const file of files) {
      try {
        lastLoaded = await uploadCustomFontFile(file);
      } catch (err) {
        errors.push(err instanceof Error ? err.message : `${file.name} yüklenemedi.`);
      }
    }

    if (lastLoaded) {
      onSelectFamily(lastLoaded.familyId);
      setStatusMsg({
        type: 'ok',
        text: `"${lastLoaded.displayName}" kalıcı font havuzuna eklendi.`,
      });
    } else if (errors.length > 0) {
      setStatusMsg({
        type: 'err',
        text: errors[0],
      });
    }
  };

  const handleDeleteCustomFont = async (font: CustomFontItem) => {
    await removeCustomFont(font.id);
    if (selectedFamily === font.familyId) {
      const fallback = getAllFontOptions()[0];
      if (fallback) onSelectFamily(fallback.familyExpr);
    }
    setStatusMsg({
      type: 'ok',
      text: `"${font.displayName}" kaldırıldı.`,
    });
  };

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <label className="text-xs font-medium text-zinc-300 flex items-center gap-1.5">
          <Type className="w-3.5 h-3.5 text-indigo-400" />
          Yazı Tipi (Font)
        </label>
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-300 hover:text-indigo-200 bg-indigo-500/15 hover:bg-indigo-500/25 border border-indigo-500/30 px-2 py-0.5 rounded-md transition"
        >
          <Upload className="w-3 h-3" />
          Font Yükle (.ttf/.otf)
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept=".ttf,.otf,.woff,.woff2"
          multiple
          className="hidden"
          onChange={handleUploadChange}
        />
      </div>

      <select
        value={selectedFamily}
        onChange={(e) => onSelectFamily(e.target.value)}
        className="w-full rounded-lg bg-zinc-950 border border-zinc-800 px-2.5 py-2 text-xs text-zinc-100 focus:outline-none focus:border-indigo-500"
      >
        {fontOptions.map((opt) => (
          <option key={opt.id} value={opt.familyExpr}>
            {opt.label}
          </option>
        ))}
      </select>

      {customFonts.length > 0 && (
        <div className="flex items-center justify-between text-[11px] text-zinc-400">
          <span>Kalıcı Font Havuzu: {customFonts.length} yüklü font</span>
          <button
            type="button"
            onClick={() => setShowManageList((s) => !s)}
            className="text-zinc-400 hover:text-zinc-200 underline"
          >
            {showManageList ? 'Gizle' : 'Yönet'}
          </button>
        </div>
      )}

      {showManageList && customFonts.length > 0 && (
        <div className="rounded-lg border border-zinc-800 bg-zinc-950/90 p-2 space-y-1 max-h-28 overflow-y-auto">
          {customFonts.map((cf) => (
            <div
              key={cf.id}
              className="flex items-center justify-between gap-2 text-[11px] px-1.5 py-1 rounded hover:bg-zinc-900"
            >
              <button
                type="button"
                onClick={() => onSelectFamily(cf.familyId)}
                className="text-left truncate text-zinc-200 hover:text-indigo-300 flex-1"
              >
                {cf.displayName}{' '}
                <span className="text-zinc-500">({cf.fileName})</span>
              </button>
              <button
                type="button"
                onClick={() => handleDeleteCustomFont(cf)}
                title="Fontu Kaldır"
                className="text-zinc-500 hover:text-rose-400 p-0.5"
              >
                <Trash2 className="w-3.5 h-3.5" />
              </button>
            </div>
          ))}
        </div>
      )}

      {statusMsg && (
        <div
          className={`flex items-center gap-1.5 text-[11px] px-2 py-1 rounded-md ${
            statusMsg.type === 'ok'
              ? 'bg-emerald-500/10 text-emerald-300 border border-emerald-500/20'
              : 'bg-rose-500/10 text-rose-300 border border-rose-500/20'
          }`}
        >
          {statusMsg.type === 'ok' ? (
            <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
          ) : (
            <AlertCircle className="w-3.5 h-3.5 shrink-0" />
          )}
          <span className="truncate">{statusMsg.text}</span>
        </div>
      )}
    </div>
  );
};
