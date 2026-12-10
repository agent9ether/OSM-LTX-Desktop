/**
 * The editor store without React: creation and undo history. editor-store.tsx adds the React
 * provider and hooks. Kept apart so the MCP editor bridge's tests can load it under node --test.
 */
import type React from 'react'
import { createStore, type StoreApi } from 'zustand/vanilla'
import type { EditorState } from './editor-state'
import { equalUndoSnapshot, getUndoSnapshot } from './editor-state'

const MAX_UNDO_HISTORY = 50

export type EditorSetStateAction = React.SetStateAction<EditorState>

export interface EditorStore {
  state: EditorState
  setStateWithHistory: (value: EditorSetStateAction) => void
  setStateWithoutHistory: (value: EditorSetStateAction) => void
}

export type EditorStoreApi = StoreApi<EditorStore>

function resolveStateAction(value: EditorSetStateAction, prev: EditorState): EditorState {
  return typeof value === 'function'
    ? (value as (prevState: EditorState) => EditorState)(prev)
    : value
}

export function createEditorStore(initialState: EditorState): EditorStoreApi {
  return createStore<EditorStore>()((set) => ({
    state: initialState,
    setStateWithHistory: (value) => {
      set((prev) => ({
        state: recordHistoryStep(prev.state, resolveStateAction(value, prev.state)),
      }))
    },
    setStateWithoutHistory: (value) => {
      set((prev) => ({
        state: resolveStateAction(value, prev.state),
      }))
    },
  }))
}

function recordHistoryStep(prev: EditorState, next: EditorState): EditorState {
  if (next === prev) return prev

  const beforeSnapshot = getUndoSnapshot(prev)
  const afterSnapshot = getUndoSnapshot(next)
  if (equalUndoSnapshot(beforeSnapshot, afterSnapshot)) return next

  return {
    ...next,
    history: {
      undoStack: [
        ...prev.history.undoStack.slice(-(MAX_UNDO_HISTORY - 1)),
        beforeSnapshot,
      ],
      redoStack: [],
    },
  }
}
