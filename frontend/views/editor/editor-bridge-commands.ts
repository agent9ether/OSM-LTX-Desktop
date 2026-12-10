/**
 * OSM: the video editor commands of the MCP editor bridge. editor-bridge-runner.tsx receives them
 * from the backend and calls runEditorCommand.
 *
 * An edit to a project open in the editor goes through that editor's store, so it shows at once and
 * is one Undo step; an edit to any other project is applied to the saved project with the same
 * functions.
 */
import { addGenericAssetToProject, addVisualAssetToProject } from '../../lib/asset-copy'
import { pathToFileUrl } from '../../lib/file-url'
import { readProject, readProjectIds } from '../../lib/project-storage'
import type { Asset, Project } from '../../types/project-model'
import { addAssetsToEditor } from './editor-actions'
import {
  EditorBridgeError,
  deleteTimelineClips,
  describeEditorState,
  moveClip,
  placeClip,
  readArgs,
  splitClip,
  trimClip,
  undoLastEdit,
  withTimeline,
  type ArgReader,
  type EditResult,
} from './editor-bridge-ops'
import { getOpenEditor } from './editor-bridge-registry'
import { getEditorModel, updatedProject } from './editor-project-bridging'
import { createInitialEditorState, type EditorState } from './editor-state'

const MEDIA_PROBE_TIMEOUT_MS = 15000

const VIDEO_EXTENSIONS = new Set(['mp4', 'mov', 'webm', 'mkv', 'avi', 'm4v'])
const IMAGE_EXTENSIONS = new Set(['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'tif', 'tiff'])
const AUDIO_EXTENSIONS = new Set(['mp3', 'wav', 'aac', 'flac', 'ogg', 'm4a', 'opus'])

type JsonObject = Record<string, unknown>
/** The ProjectContext calls a command needs. */
export interface EditorBridgeProjects {
  setProject: (id: string, project: Project) => void
  createProject: (name: string) => Project
}
type ProjectsApi = EditorBridgeProjects

function mediaType(path: string): Asset['type'] {
  const ext = path.split('.').pop()?.toLowerCase() ?? ''
  if (VIDEO_EXTENSIONS.has(ext)) return 'video'
  if (IMAGE_EXTENSIONS.has(ext)) return 'image'
  if (AUDIO_EXTENSIONS.has(ext)) return 'audio'
  throw new EditorBridgeError(`'${path}' is not a video, image or audio file the editor can use.`)
}

function probeDuration(path: string, kind: 'video' | 'audio'): Promise<number> {
  return new Promise((resolve, reject) => {
    const media = document.createElement(kind)
    const timer = setTimeout(() => reject(new EditorBridgeError(`Timed out reading the length of '${path}'.`)), MEDIA_PROBE_TIMEOUT_MS)
    media.preload = 'metadata'
    media.onloadedmetadata = () => {
      clearTimeout(timer)
      if (Number.isFinite(media.duration) && media.duration > 0) resolve(media.duration)
      else reject(new EditorBridgeError(`Could not read the length of '${path}'.`))
    }
    media.onerror = () => {
      clearTimeout(timer)
      reject(new EditorBridgeError(`Could not open '${path}' as ${kind}.`))
    }
    media.src = pathToFileUrl(path)
  })
}

async function importMedia(projectId: string, path: string, name: string | undefined): Promise<Asset> {
  const type = mediaType(path)
  let storedPath: string
  let extras: Partial<Asset> = {}
  if (type === 'audio') {
    const copied = await addGenericAssetToProject(path, projectId)
    if (!copied) throw new EditorBridgeError(`Could not copy '${path}' into the project.`)
    storedPath = copied.path
  } else {
    const copied = await addVisualAssetToProject(path, projectId, type === 'video' ? 'video' : 'image')
    if (!copied) throw new EditorBridgeError(`Could not copy '${path}' into the project. Check that the file exists.`)
    storedPath = copied.path
    extras = {
      bigThumbnailPath: copied.bigThumbnailPath,
      smallThumbnailPath: copied.smallThumbnailPath,
      width: copied.width,
      height: copied.height,
    }
  }
  const duration = type === 'image' ? undefined : await probeDuration(storedPath, type === 'video' ? 'video' : 'audio')
  const fileName = path.split(/[\\/]/).pop() ?? path
  return {
    id: `asset-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`,
    type,
    path: storedPath,
    ...extras,
    prompt: name ?? `Imported: ${fileName}`,
    resolution: 'imported',
    duration,
    createdAt: Date.now(),
  }
}

function requireProject(projectId: string) {
  const project = readProject(projectId)
  if (!project) throw new EditorBridgeError(`No project '${projectId}'. Call list_projects for project ids.`)
  return project
}

/** Apply ``edit`` to the project: through its open editor (one Undo step), else to the saved copy. */
function applyEdit(
  projects: ProjectsApi,
  projectId: string,
  edit: (state: EditorState) => EditResult,
  { recordHistory = true }: { recordHistory?: boolean } = {},
): JsonObject {
  const store = getOpenEditor(projectId)
  if (store) {
    const { state, result } = edit(store.getState().state)
    if (recordHistory) store.getState().setStateWithHistory(state)
    else store.getState().setStateWithoutHistory(state)
    return { ...result, applied_to: 'open editor' }
  }
  const project = requireProject(projectId)
  const { state, result } = edit(createInitialEditorState(getEditorModel(project)))
  projects.setProject(projectId, updatedProject(project, state.editorModel))
  return { ...result, applied_to: 'saved project' }
}

function currentState(projectId: string): EditorState {
  const store = getOpenEditor(projectId)
  if (store) return store.getState().state
  return createInitialEditorState(getEditorModel(requireProject(projectId)))
}

/** An edit on the timeline named by ``timeline_id`` (else the active one). */
function timelineEdit(args: ArgReader, run: (state: EditorState) => EditResult) {
  const timelineId = args.optionalString('timeline_id')
  return (state: EditorState) => run(withTimeline(state, timelineId))
}

export async function runEditorCommand(projects: ProjectsApi, op: string, rawArgs: JsonObject): Promise<JsonObject> {
  const args = readArgs(rawArgs)
  switch (op) {
    case 'list_projects':
      return {
        projects: readProjectIds().flatMap((id) => {
          const project = readProject(id)
          if (!project) return []
          return [{
            id: project.id,
            name: project.name,
            updated_at: project.updatedAt,
            timelines: project.timelines.length,
            assets: project.assets.length,
            open_in_editor: getOpenEditor(project.id) !== undefined,
          }]
        }),
      }
    case 'get_project': {
      const projectId = args.string('project_id')
      const project = requireProject(projectId)
      return {
        id: project.id,
        name: project.name,
        open_in_editor: getOpenEditor(projectId) !== undefined,
        ...describeEditorState(currentState(projectId)),
      }
    }
    case 'create_project': {
      const project = projects.createProject(args.string('name'))
      return { project_id: project.id, timeline_id: project.activeTimelineId ?? null }
    }
    case 'add_media': {
      const projectId = args.string('project_id')
      requireProject(projectId)
      const paths = args.stringList('paths')
      const name = args.optionalString('name')
      const assets: Asset[] = []
      for (const path of paths) assets.push(await importMedia(projectId, path, name))
      const applied = applyEdit(projects, projectId, (state) => ({
        state: addAssetsToEditor(state, assets),
        result: {},
      }))
      return {
        ...applied,
        assets: assets.map((asset) => ({ id: asset.id, type: asset.type, duration: asset.duration ?? null, path: asset.path })),
      }
    }
    case 'place_clip':
      return applyEdit(projects, args.string('project_id'), timelineEdit(args, (state) => placeClip(state, args)))
    case 'move_clip':
      return applyEdit(projects, args.string('project_id'), timelineEdit(args, (state) => moveClip(state, args)))
    case 'trim_clip':
      return applyEdit(projects, args.string('project_id'), timelineEdit(args, (state) => trimClip(state, args)))
    case 'split_clip':
      return applyEdit(projects, args.string('project_id'), timelineEdit(args, (state) => splitClip(state, args)))
    case 'delete_clips':
      return applyEdit(
        projects,
        args.string('project_id'),
        timelineEdit(args, (state) => deleteTimelineClips(state, args, rawArgs.keep_linked === true)),
      )
    case 'undo': {
      const projectId = args.string('project_id')
      if (!getOpenEditor(projectId)) {
        throw new EditorBridgeError('Undo works only while the project is open in the editor. Open it in OSM Desktop first.')
      }
      return applyEdit(projects, projectId, undoLastEdit, { recordHistory: false })
    }
    default:
      throw new EditorBridgeError(`Unknown editor command '${op}'.`)
  }
}
