/**
 * OSM: the editor stores of open projects, by project id. The MCP editor bridge applies an edit to the
 * open editor's store when the project is open (so the user sees it and can undo it), and to the saved
 * project otherwise. VideoEditor registers its store while it is mounted.
 */
import type { EditorStoreApi } from './editor-store-core'

const openEditors = new Map<string, EditorStoreApi>()

export function registerOpenEditor(projectId: string, store: EditorStoreApi): () => void {
  openEditors.set(projectId, store)
  return () => {
    if (openEditors.get(projectId) === store) openEditors.delete(projectId)
  }
}

export function getOpenEditor(projectId: string): EditorStoreApi | undefined {
  return openEditors.get(projectId)
}
