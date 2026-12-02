import React, { useCallback, useEffect, useState } from 'react';
import { Layout } from './components/Layout';
import { CropModule } from './modules/CropModule';
import { EnhanceModule } from './modules/EnhanceModule';
import { PostEditorModule } from './modules/PostEditorModule';
import { StoryStudioModule } from './modules/StoryStudioModule';
import { BackendHealth, ModuleId, TransferredAsset } from './types/studio';
import { initCustomFonts } from './utils/fontStore';

export const App: React.FC = () => {
  const [activeModule, setActiveModule] = useState<ModuleId>('crop');
  const [visitedModules, setVisitedModules] = useState<Record<ModuleId, boolean>>({
    crop: true,
    enhance: false,
    post: false,
    story: false,
  });

  const [pendingTransfer, setPendingTransfer] = useState<{
    target: ModuleId;
    asset: TransferredAsset;
  } | null>(null);

  const [backendHealth, setBackendHealth] = useState<BackendHealth>({
    online: false,
    checking: true,
    engine: '',
    modelsLoaded: [],
  });

  const checkHealth = useCallback(async () => {
    setBackendHealth((prev) => ({ ...prev, checking: true }));
    try {
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), 2000);
      const res = await fetch('/api/health', { signal: ctrl.signal });
      clearTimeout(timer);
      if (!res.ok) throw new Error('Health not ok');
      const data = await res.json();
      setBackendHealth({
        online: data?.status === 'ok',
        checking: false,
        engine: String(data?.engine || 'Python FastAPI'),
        modelsLoaded: Array.isArray(data?.models_loaded) ? data.models_loaded : [],
      });
    } catch {
      setBackendHealth({
        online: false,
        checking: false,
        engine: '',
        modelsLoaded: [],
      });
    }
  }, []);

  useEffect(() => {
    void initCustomFonts();
    void checkHealth();
  }, [checkHealth]);

  const handleSelectModule = useCallback((mod: ModuleId) => {
    setVisitedModules((prev) => (prev[mod] ? prev : { ...prev, [mod]: true }));
    setActiveModule(mod);
  }, []);

  const handleTransferToModule = useCallback(
    (target: ModuleId, fileOrFiles: File | File[]) => {
      const list = Array.isArray(fileOrFiles) ? fileOrFiles : [fileOrFiles];
      if (list.length === 0) return;
      const first = list[0];
      const asset: TransferredAsset = {
        id: `tr_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
        file: first,
        files: list,
        name: first.name,
        sourceModule: activeModule,
        timestamp: Date.now(),
      };
      setVisitedModules((prev) => (prev[target] ? prev : { ...prev, [target]: true }));
      setPendingTransfer({ target, asset });
      setActiveModule(target);
    },
    [activeModule]
  );

  const clearPendingTransfer = useCallback(() => {
    setPendingTransfer(null);
  }, []);

  return (
    <Layout
      activeModule={activeModule}
      onSelectModule={handleSelectModule}
      backendHealth={backendHealth}
      onRefreshHealth={checkHealth}
    >
      {visitedModules.crop && (
        <div className={activeModule === 'crop' ? 'h-full w-full' : 'hidden'}>
          <CropModule
            incomingAsset={
              pendingTransfer?.target === 'crop' ? pendingTransfer.asset : null
            }
            onConsumeIncoming={clearPendingTransfer}
            onTransferToModule={handleTransferToModule}
            backendOnline={backendHealth.online}
          />
        </div>
      )}

      {visitedModules.enhance && (
        <div className={activeModule === 'enhance' ? 'h-full w-full' : 'hidden'}>
          <EnhanceModule
            incomingAsset={
              pendingTransfer?.target === 'enhance' ? pendingTransfer.asset : null
            }
            onConsumeIncoming={clearPendingTransfer}
            onTransferToModule={handleTransferToModule}
            onRefreshHealth={checkHealth}
          />
        </div>
      )}

      {visitedModules.post && (
        <div className={activeModule === 'post' ? 'h-full w-full' : 'hidden'}>
          <PostEditorModule
            incomingAsset={
              pendingTransfer?.target === 'post' ? pendingTransfer.asset : null
            }
            onConsumeIncoming={clearPendingTransfer}
            onTransferToModule={handleTransferToModule}
          />
        </div>
      )}

      {visitedModules.story && (
        <div className={activeModule === 'story' ? 'h-full w-full' : 'hidden'}>
          <StoryStudioModule
            incomingAsset={
              pendingTransfer?.target === 'story' ? pendingTransfer.asset : null
            }
            onConsumeIncoming={clearPendingTransfer}
          />
        </div>
      )}
    </Layout>
  );
};

export default App;
