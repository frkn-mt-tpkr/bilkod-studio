/**
 * Kırp → Netleştir: the photo is handed over at its REAL resolution (not stretched to the post size), so the AI
 * enlarges real pixels. The post size it should end up at travels with the file here.
 */
const targets = new WeakMap<File, { width: number; height: number }>();

export function setTargetSize(file: File, width: number, height: number): void {
  targets.set(file, { width, height });
}

export function getTargetSize(file: File): { width: number; height: number } | null {
  return targets.get(file) ?? null;
}
