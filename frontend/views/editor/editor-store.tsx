import React, { createContext, useCallback, useContext, useMemo } from 'react'
import { useStoreWithEqualityFn } from 'zustand/traditional'
import type { EditorState } from './editor-state'
import { type EditorSetStateAction, type EditorStoreApi } from './editor-store-core'
import * as editorActions from './editor-actions'

export { createEditorStore, type EditorStoreApi } from './editor-store-core'

const EditorStoreContext = createContext<EditorStoreApi | null>(null)

export interface EditorStoreProviderProps {
  store: EditorStoreApi
  children: React.ReactNode
}

export function EditorStoreProvider({ store, children }: EditorStoreProviderProps) {
  return (
    <EditorStoreContext.Provider value={store}>
      {children}
    </EditorStoreContext.Provider>
  )
}

function useEditorStoreContext(): EditorStoreApi {
  const store = useContext(EditorStoreContext)
  if (!store) throw new Error('EditorStoreProvider is missing')
  return store
}

export function useEditorStore<T>(
  selector: (state: EditorState) => T,
  equalityFn?: (left: T, right: T) => boolean,
): T {
  const store = useEditorStoreContext()
  return useStoreWithEqualityFn(store, state => selector(state.state), equalityFn)
}

export function useEditorGetState(): () => EditorState {
  const store = useEditorStoreContext()
  return useCallback(() => store.getState().state, [store])
}

function useEditorStoreSetStateWithHistory(): (value: EditorSetStateAction) => void {
  const store = useEditorStoreContext()
  return useCallback((value: EditorSetStateAction) => {
    store.getState().setStateWithHistory(value)
  }, [store])
}

function useEditorStoreSetStateWithoutHistory(): (value: EditorSetStateAction) => void {
  const store = useEditorStoreContext()
  return useCallback((value: EditorSetStateAction) => {
    store.getState().setStateWithoutHistory(value)
  }, [store])
}

type EditorActionModule = typeof editorActions

type ReducerActionKeys = {
  [K in keyof EditorActionModule]:
    EditorActionModule[K] extends (state: EditorState, ...args: any[]) => EditorState ? K : never
}[keyof EditorActionModule]

export type EditorActions = {
  [K in ReducerActionKeys]:
    EditorActionModule[K] extends (state: EditorState, ...args: infer A) => EditorState
      ? (...args: A) => void
      : never
}

export function useEditorActions(): EditorActions {
  const setStateWithHistory = useEditorStoreSetStateWithHistory()
  const setStateWithoutHistory = useEditorStoreSetStateWithoutHistory()
  return useMemo(() => {
    const actions = {} as EditorActions
    const source = editorActions as Record<string, (...args: any[]) => any>

    for (const [key, action] of Object.entries(source)) {
      ;(actions as Record<string, (...args: any[]) => void>)[key] = (...args: any[]) => {
        const apply = key === 'undo' || key === 'redo'
          ? setStateWithoutHistory
          : setStateWithHistory
        apply(prev => action(prev, ...args))
      }
    }
    return actions
  }, [setStateWithHistory, setStateWithoutHistory])
}
