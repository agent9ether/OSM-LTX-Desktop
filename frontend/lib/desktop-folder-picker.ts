/** OSM: the desktop app's folder picker for dual-host screens. Absent outside Electron (the phone remote). */

export function canPickFolder(): boolean {
  return typeof window !== "undefined" && Boolean(window.electronAPI?.showOpenDirectoryDialog);
}

/** The folder the user picked, or null if they cancelled or there is no picker. */
export async function pickFolder(title: string): Promise<string | null> {
  if (!canPickFolder()) return null;
  return (await window.electronAPI.showOpenDirectoryDialog({ title })) ?? null;
}
