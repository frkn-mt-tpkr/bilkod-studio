/**
 * Tells the local app that this tab is open, so the app can close itself once the studio tab is closed
 * (no separate "close" script). A refresh sends "bye" and then a new "beat" right away, so it closes nothing.
 */
const BEAT_MS = 10_000;

export function startPresence(): void {
  const tab = `t${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`;
  const url = (event: 'beat' | 'bye') => `/api/presence?event=${event}&tab=${tab}`;
  const beat = () => {
    void fetch(url('beat'), { method: 'POST', keepalive: true }).catch(() => undefined);
  };
  beat();
  window.setInterval(beat, BEAT_MS);
  document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible') beat();
  });
  window.addEventListener('pageshow', beat); // back/forward cache restore
  window.addEventListener('pagehide', () => {
    if (!navigator.sendBeacon?.(url('bye'))) {
      void fetch(url('bye'), { method: 'POST', keepalive: true }).catch(() => undefined);
    }
  });
}
