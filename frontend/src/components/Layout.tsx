import React, { useEffect } from 'react';
import {
  Crop,
  Sparkles,
  SlidersHorizontal,
  Smartphone,
  ShieldCheck,
  RefreshCw,
  Layers,
} from 'lucide-react';
import { BackendHealth, ModuleId } from '../types/studio';

interface LayoutProps {
  activeModule: ModuleId;
  onSelectModule: (mod: ModuleId) => void;
  backendHealth: BackendHealth;
  onRefreshHealth: () => void;
  children: React.ReactNode;
}

const MODULE_TABS: {
  id: ModuleId;
  label: string;
  shortDesc: string;
  icon: React.ComponentType<{ className?: string }>;
}[] = [
  {
    id: 'crop',
    label: 'Boyutlandır & Kırp',
    shortDesc: 'Tekli & Toplu Kadraj',
    icon: Crop,
  },
  {
    id: 'enhance',
    label: 'AI Kalite Artırma',
    shortDesc: 'Doğal Netlik & 2x/4x',
    icon: Sparkles,
  },
  {
    id: 'post',
    label: 'Post Editörü',
    shortDesc: 'Renk & Çoklu Metin',
    icon: SlidersHorizontal,
  },
  {
    id: 'story',
    label: 'Story & Soru Stüdyosu',
    shortDesc: '1080×1920 Şablonlar',
    icon: Smartphone,
  },
];

export const Layout: React.FC<LayoutProps> = ({
  activeModule,
  onSelectModule,
  backendHealth,
  onRefreshHealth,
  children,
}) => {
  // Alt+1..4 switches between the four studio modules (works even while typing,
  // since Alt+digit never produces text on a Turkish layout).
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (!e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const idx = ['1', '2', '3', '4'].indexOf(e.key);
      if (idx < 0) return;
      const tab = MODULE_TABS[idx];
      if (!tab) return;
      e.preventDefault();
      onSelectModule(tab.id);
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onSelectModule]);

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-zinc-950 text-zinc-100 select-none">
      {/* Top Studio Header */}
      <header className="h-14 shrink-0 border-b border-zinc-800/90 bg-zinc-950/95 backdrop-blur px-4 flex items-center justify-between gap-3 z-30">
        {/* Brand */}
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 flex items-center justify-center shadow-sm shadow-indigo-500/20 shrink-0">
            <Layers className="w-4 h-4 text-white" />
          </div>
          <div className="leading-tight hidden sm:block">
            <div className="text-sm font-semibold tracking-tight text-zinc-100">
              Bilkod Studio
            </div>
            <div className="text-[11px] text-zinc-400">
              Sosyal Medya Görsel Stüdyosu
            </div>
          </div>
        </div>

        {/* 4 Core Module Tabs */}
        <nav className="flex items-center gap-1 bg-zinc-900/90 p-1 rounded-xl border border-zinc-800/90 overflow-x-auto max-w-full">
          {MODULE_TABS.map((tab, tabIndex) => {
            const Icon = tab.icon;
            const isActive = activeModule === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onSelectModule(tab.id)}
                title={`${tab.label} — ${tab.shortDesc} (Alt+${tabIndex + 1})`}
                aria-current={isActive ? 'page' : undefined}
                className={`flex items-center gap-2 px-3 py-1.5 rounded-lg text-xs font-medium transition-all whitespace-nowrap focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/70 ${
                  isActive
                    ? 'bg-indigo-600 text-white shadow-sm shadow-indigo-600/30'
                    : 'text-zinc-400 hover:text-zinc-100 hover:bg-zinc-800/70'
                }`}
              >
                <Icon className={`w-3.5 h-3.5 ${isActive ? 'text-white' : 'text-zinc-400'}`} />
                <span>{tab.label}</span>
                <kbd
                  className={`hidden 2xl:inline font-mono text-[9px] px-1 rounded border ${
                    isActive
                      ? 'border-indigo-300/40 text-indigo-100/80'
                      : 'border-zinc-700 text-zinc-500'
                  }`}
                >
                  {tabIndex + 1}
                </kbd>
              </button>
            );
          })}
        </nav>

        {/* Local Status Badge */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onRefreshHealth}
            title={
              backendHealth.online
                ? `Yerel Python AI Servisi Aktif (${backendHealth.engine || 'Hazır'}) — Yenilemek için tıklayın`
                : 'Tarayıcı İçi Çevrimdışı Mod Aktif — Yerel AI servisini tekrar kontrol etmek için tıklayın'
            }
            aria-label={backendHealth.online ? 'AI motoru hazır, yenile' : 'Tarayıcı modu, AI motorunu tekrar kontrol et'}
            className="flex items-center gap-2 px-2.5 py-1 rounded-lg border border-zinc-800 bg-zinc-900/80 hover:bg-zinc-800/80 transition text-[11px] text-zinc-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-indigo-400/70"
          >
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            <span className="hidden md:inline font-medium text-zinc-300">%100 Yerel</span>
            <span className="text-zinc-600 hidden md:inline">•</span>
            <span className="flex items-center gap-1.5">
              <span
                className={`w-2 h-2 rounded-full ${
                  backendHealth.checking
                    ? 'bg-amber-400 animate-pulse'
                    : backendHealth.online
                    ? 'bg-emerald-400'
                    : 'bg-amber-400'
                }`}
              />
              <span className="hidden lg:inline text-zinc-400">
                {backendHealth.online ? 'AI Motoru Hazır' : 'Tarayıcı Modu'}
              </span>
            </span>
            <RefreshCw
              className={`w-3 h-3 text-zinc-500 ${backendHealth.checking ? 'animate-spin' : ''}`}
            />
          </button>
        </div>
      </header>

      {/* Active Workspace Area */}
      <main className="flex-1 min-h-0 w-full overflow-hidden">{children}</main>
    </div>
  );
};
