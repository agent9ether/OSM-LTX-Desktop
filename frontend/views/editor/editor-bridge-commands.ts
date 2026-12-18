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
import { assetSchema, episodeSchema, ingredientSchema, sceneSchema } from '../../types/project-model'
import { z } from 'zod'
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
import { addEpisode, addSceneToEpisode, setSceneEpisode } from '../storyboard/episodes-model'
import { getEditorModel, updatedProject } from './editor-project-bridging'
import { createInitialEditorState, type EditorState } from './editor-state'
import { loadEditorDocument } from './editor-actions'
import {
  addVideoVersion,
  buildStoryboardTimeline,
  deleteScene,
  createScene,
  currentVersion,
  moveScene,
  sceneVersions,
  setCurrentVersion,
  updateScene,
  withEvent,
  type SceneEdit,
} from '../storyboard/storyboard-model'
import { sceneStatusValues, type IngredientImage, type SceneStatus } from '../../types/project-model'
import {
  addIngredient,
  addIngredientImages,
  createIngredient,
  findIngredient,
  ingredientUsage,
  isIngredientType,
  linkIngredient,
  mainImage,
  setStartFrame,
  unlinkIngredient,
  updateIngredient,
  type IngredientEdit,
} from '../ingredients/ingredients-model'
import { ingredientTypeValues, sceneTransitionValues, versionVerdictValues } from '../../types/project-model'
import {
  addComment,
  isTransition,
  isVerdict,
  sceneRanges,
  setCommentResolved,
  setSceneTransition,
  setVersionVerdict,
  versionNote,
  versionVerdict,
} from '../storyboard/review-model'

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

function sceneEdit(args: ArgReader): SceneEdit {
  const edit: SceneEdit = {}
  for (const [field, key] of [['act', 'act'], ['prompt', 'prompt'], ['dialog', 'dialog'], ['shotNotes', 'shot_notes']] as const) {
    const value = args.optionalString(key)
    if (value !== undefined) edit[field] = value
  }
  const status = args.optionalString('status')
  if (status !== undefined) {
    if (!(sceneStatusValues as readonly string[]).includes(status)) {
      throw new EditorBridgeError(`'status' must be one of ${sceneStatusValues.join(', ')}.`)
    }
    edit.status = status as SceneStatus
  }
  const duration = args.optionalNumber('duration')
  if (duration !== undefined) edit.duration = duration
  return edit
}

function optionalStringList(raw: JsonObject, name: string): string[] {
  const value = raw[name]
  if (value === undefined || value === null) return []
  if (!Array.isArray(value) || !value.every((item) => typeof item === 'string')) {
    throw new EditorBridgeError(`'${name}' must be a list of strings.`)
  }
  return value as string[]
}

function ingredientEdit(args: ArgReader, raw: JsonObject): IngredientEdit {
  const changes: IngredientEdit = {}
  for (const [field, key] of [['description', 'description'], ['promptSnippet', 'prompt_snippet'], ['notes', 'notes']] as const) {
    const value = args.optionalString(key)
    if (value !== undefined) changes[field] = value
  }
  if (raw.tags !== undefined && raw.tags !== null) changes.tags = optionalStringList(raw, 'tags')
  const strength = args.optionalNumber('strength')
  if (strength !== undefined) changes.strength = strength
  return changes
}

/** Copy image files into the project folder (with thumbnails). Every path is checked before any is
 * copied, so a bad path leaves no stray copies behind. */
async function copyImages(projectId: string, paths: string[]): Promise<IngredientImage[]> {
  for (const path of paths) {
    if (mediaType(path) !== 'image') throw new EditorBridgeError(`'${path}' is not an image.`)
  }
  const images: IngredientImage[] = []
  for (const path of paths) {
    const copied = await addVisualAssetToProject(path, projectId, 'image')
    if (!copied) throw new EditorBridgeError(`Could not copy '${path}' into the project. Check that the file exists.`)
    images.push({ ...copied, createdAt: Date.now() })
  }
  return images
}

function describeIngredients(project: Project): Record<string, unknown>[] {
  return project.ingredients.map((ingredient) => ({
    id: ingredient.id,
    type: ingredient.type,
    name: ingredient.name,
    description: ingredient.description,
    tags: ingredient.tags,
    prompt_snippet: ingredient.promptSnippet,
    notes: ingredient.notes,
    strength: ingredient.strength,
    images: ingredient.images.length,
    main_image: mainImage(ingredient)?.path ?? null,
    versions: ingredient.versions.length,
    used_in_scenes: ingredientUsage(project, ingredient.id).map(({ number }) => number),
  }))
}

// OSM: the choices the Storyboard screen offers. Scene generation renders 16:9 / 540p for anything else.
export const STORYBOARD_ASPECT_RATIOS = ['16:9', '21:9', '4:3', '1:1', '9:16']
export const STORYBOARD_RESOLUTIONS = ['360p', '540p', '720p', '1080p']
export const STORYBOARD_FPS = [24, 25, 48, 50]

/** The storyboard settings a set_storyboard_settings call names, checked. Refuses unknown values and an empty call. */
function storyboardChanges(raw: Record<string, unknown>): Partial<Project['storyboard']> {
  const changes: Partial<Project['storyboard']> = {}
  const pick = <T,>(name: string, allowed: readonly T[]): T | undefined => {
    const value = raw[name]
    if (value === undefined || value === null) return undefined
    if (!allowed.includes(value as T)) throw new EditorBridgeError(`${name} must be one of ${allowed.join(', ')}.`)
    return value as T
  }
  const aspectRatio = pick('aspect_ratio', STORYBOARD_ASPECT_RATIOS)
  const resolution = pick('resolution', STORYBOARD_RESOLUTIONS)
  const fps = pick('fps', STORYBOARD_FPS)
  const fadeOut = raw.fade_out
  if (fadeOut !== undefined && fadeOut !== null && typeof fadeOut !== 'boolean') {
    throw new EditorBridgeError('fade_out must be true or false.')
  }
  if (aspectRatio !== undefined) changes.aspectRatio = aspectRatio
  if (resolution !== undefined) changes.resolution = resolution
  if (fps !== undefined) changes.fps = fps
  if (typeof fadeOut === 'boolean') changes.fadeOut = fadeOut
  if (Object.keys(changes).length === 0) {
    throw new EditorBridgeError('Give at least one of aspect_ratio, resolution, fps, fade_out.')
  }
  return changes
}

function saveProject(projects: ProjectsApi, projectId: string, change: (project: Project) => Project): void {
  projects.setProject(projectId, change(requireProject(projectId)))
}

function describeScenes(project: Project): Record<string, unknown>[] {
  const ranges = sceneRanges(project)
  return project.scenes.map((scene, index) => {
    const take = currentVersion(project, scene)
    const versions = sceneVersions(project, scene)
    const range = ranges[index]
    return {
      id: scene.id,
      number: index + 1,
      title: scene.title,
      act: scene.act,
      status: scene.status,
      duration: scene.duration,
      prompt: scene.prompt,
      dialog: scene.dialog,
      shot_notes: scene.shotNotes,
      episode_id: scene.episodeId,
      versions: versions.length,
      current_version: versions.find((version) => version.current) ? versions.findIndex((version) => version.current) + 1 : null,
      current_video: take?.path ?? null,
      generating: scene.pendingGenerationId !== null,
      last_error: scene.lastError,
      start: Math.round(range.start * 100) / 100,
      end: Math.round(range.end * 100) / 100,
      transition: scene.transition,
      version_reviews: versions.map((version) => ({
        version: version.index + 1,
        verdict: versionVerdict(scene, version.take.path),
        note: versionNote(scene, version.take.path),
      })),
      comments: scene.comments.map((comment) => ({
        id: comment.id,
        author: comment.author,
        text: comment.text,
        at: comment.at,
        resolved: comment.resolved,
      })),
      recent_history: scene.events.slice(-5).map((event) => event.text),
    }
  })
}

/** Lay the scenes' current versions out as a new timeline. With the project open in the editor, the
 * editor's unsaved state is the base and the result goes into the editor (one Undo step). */
function storyboardToTimeline(projects: ProjectsApi, projectId: string, episodeId: string | null = null): JsonObject {
  const saved = requireProject(projectId)
  const store = getOpenEditor(projectId)
  const base = store ? updatedProject(saved, store.getState().state.editorModel) : saved
  const built = buildStoryboardTimeline(base, episodeId)
  if (store) {
    store.getState().setStateWithHistory((prev) => loadEditorDocument(prev, getEditorModel(built.project)))
  }
  projects.setProject(projectId, built.project)
  return { timeline_id: built.timelineId, skipped_scenes: built.skipped, applied_to: store ? 'open editor' : 'saved project' }
}

const snapshotSchema = z.object({
  scenes: z.array(sceneSchema),
  ingredients: z.array(ingredientSchema),
  assets: z.array(assetSchema),
  episodes: z.array(episodeSchema).default([]),
})
type StoryboardSnapshot = z.infer<typeof snapshotSchema>

/** What an assistant storyboard change can touch: scenes, ingredients, and the assets whose versions it adds. */
export function storyboardSnapshot(project: Project): StoryboardSnapshot {
  return { scenes: project.scenes, ingredients: project.ingredients, assets: project.assets, episodes: project.episodes }
}

function parseSnapshot(value: unknown): StoryboardSnapshot {
  const parsed = snapshotSchema.safeParse(value)
  if (!parsed.success) throw new EditorBridgeError('snapshot must be a storyboard_snapshot result.')
  return parsed.data
}

/** Put scenes and ingredients back as they were. Assets the snapshot knew get their old versions back;
 * assets added since stay, so media the user imported meanwhile is not lost. */
export function restoreStoryboard(project: Project, snapshot: StoryboardSnapshot): Project {
  const before = new Map(snapshot.assets.map((asset) => [asset.id, asset]))
  return {
    ...project,
    scenes: snapshot.scenes,
    ingredients: snapshot.ingredients,
    episodes: snapshot.episodes,
    assets: project.assets.map((asset) => before.get(asset.id) ?? asset),
  }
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
        storyboard: project.storyboard,
        scenes: describeScenes(project),
        ingredients: describeIngredients(project),
        episodes: project.episodes.map((episode) => ({ id: episode.id, title: episode.title })),
      }
    }
    case 'add_scene': {
      const projectId = args.string('project_id')
      const scene = createScene({ title: args.string('title'), ...sceneEdit(args) })
      // OSM: into an episode when given; an unknown one is refused before anything changes.
      saveProject(projects, projectId, (project) => addSceneToEpisode(project, scene, args.optionalString('episode_id') ?? null, args.optionalString('after_scene_id') ?? null))
      return { scene_id: scene.id }
    }
    case 'update_scene': {
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      const title = args.optionalString('title')
      const assetId = args.optionalString('asset_id')
      saveProject(projects, projectId, (project) => {
        const edited = updateScene(project, sceneId, { ...sceneEdit(args), ...(title ? { title } : {}) })
        // OSM: episode_id moves the scene ("" takes it out of its episode); left out, it stays.
        const next = typeof rawArgs.episode_id === 'string' ? setSceneEpisode(edited, sceneId, rawArgs.episode_id || null) : edited
        if (assetId === undefined) return next
        const asset = next.assets.find((candidate) => candidate.id === assetId)
        if (!asset || asset.type !== 'video') throw new EditorBridgeError('asset_id must name an existing video asset in this project.')
        const scene = next.scenes.find((candidate) => candidate.id === sceneId)!
        if (scene.pendingGenerationId) throw new EditorBridgeError('Wait for this scene generation before attaching an existing video.')
        if (scene.assetId && scene.assetId !== assetId) {
          if (rawArgs.append_asset_version !== true) throw new EditorBridgeError('This scene already has another video asset; its versions were preserved.')
          const take = {
            path: asset.path, bigThumbnailPath: asset.bigThumbnailPath, smallThumbnailPath: asset.smallThumbnailPath,
            width: asset.width, height: asset.height, createdAt: asset.createdAt,
          }
          return addVideoVersion(next, sceneId, take, asset.duration ?? 0, 'Edited video appended from Assets')
        }
        if (scene.assetId === assetId) return next
        return { ...next, scenes: next.scenes.map((candidate) => candidate.id !== sceneId ? candidate : withEvent({ ...candidate, assetId }, 'Existing video attached from project Assets')) }
      })
      return { scene_id: sceneId }
    }
    case 'move_scene': {
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      const position = args.number('position')
      saveProject(projects, projectId, (project) => moveScene(project, sceneId, Math.round(position) - 1))
      return { scene_id: sceneId }
    }
    case 'set_scene_version': {
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      const version = args.number('version')
      saveProject(projects, projectId, (project) => setCurrentVersion(project, sceneId, Math.round(version) - 1))
      return { scene_id: sceneId, current_version: Math.round(version) }
    }
    case 'generate_scene': {
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      requireProject(projectId)
      // Loaded on use: the generation client is not needed for any other command.
      const { queueSceneGeneration } = await import('../storyboard/scene-generation')
      const startFramePath = args.optionalString('start_frame_path')
      if (startFramePath && !IMAGE_EXTENSIONS.has(startFramePath.split('.').pop()?.toLowerCase() ?? '')) {
        throw new EditorBridgeError('start_frame_path must name an image file.')
      }
      const generationId = await queueSceneGeneration(projects, projectId, sceneId, startFramePath)
      return { scene_id: sceneId, generation_id: generationId }
    }
    case 'add_scene_comment': {
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      const at = args.optionalNumber('at')
      let commentId = ''
      saveProject(projects, projectId, (project) => {
        const added = addComment(project, sceneId, args.string('text'), { author: args.optionalString('author') ?? 'Agent', at: at ?? null })
        commentId = added.commentId
        return added.project
      })
      return { comment_id: commentId }
    }
    case 'resolve_scene_comment': {
      const projectId = args.string('project_id')
      const resolved = rawArgs.resolved !== false
      saveProject(projects, projectId, (project) => setCommentResolved(project, args.string('scene_id'), args.string('comment_id'), resolved))
      return { resolved }
    }
    case 'set_version_verdict': {
      const projectId = args.string('project_id')
      const verdict = args.string('verdict')
      if (!isVerdict(verdict)) throw new EditorBridgeError(`'verdict' must be one of ${versionVerdictValues.join(', ')}.`)
      const version = Math.round(args.number('version'))
      saveProject(projects, projectId, (project) => setVersionVerdict(project, args.string('scene_id'), version - 1, verdict, args.optionalString('note')))
      return { version, verdict }
    }
    case 'set_storyboard_settings': {
      const projectId = args.string('project_id')
      const changes = storyboardChanges(rawArgs)
      saveProject(projects, projectId, (project) => ({ ...project, storyboard: { ...project.storyboard, ...changes } }))
      return { storyboard: requireProject(projectId).storyboard }
    }
    case 'delete_scene': {
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      saveProject(projects, projectId, (project) => deleteScene(project, sceneId))
      return { deleted_scene_id: sceneId }
    }
    case 'storyboard_snapshot': {
      const project = requireProject(args.string('project_id'))
      return { snapshot: storyboardSnapshot(project) }
    }
    case 'restore_storyboard': {
      const projectId = args.string('project_id')
      const snapshot = parseSnapshot(rawArgs.snapshot)
      saveProject(projects, projectId, (project) => restoreStoryboard(project, snapshot))
      return { restored: true }
    }
    case 'set_scene_transition': {
      const projectId = args.string('project_id')
      const transition = args.string('transition')
      if (!isTransition(transition)) throw new EditorBridgeError(`'transition' must be one of ${sceneTransitionValues.join(', ')}.`)
      saveProject(projects, projectId, (project) => setSceneTransition(project, args.string('scene_id'), transition))
      return { transition }
    }
    case 'swap_scene_character': {
      // OSM: Character Swap of the scene's current version through OpenJutsu (scene-swap.ts).
      const projectId = args.string('project_id')
      const sceneId = args.string('scene_id')
      requireProject(projectId)
      const { queueSceneCharacterSwap } = await import('../storyboard/scene-swap')
      const generationId = await queueSceneCharacterSwap(projects, projectId, sceneId, args.string('ingredient_id'))
      return { scene_id: sceneId, generation_id: generationId }
    }
    case 'add_ingredient': {
      const projectId = args.string('project_id')
      requireProject(projectId)
      const type = args.string('type')
      if (!isIngredientType(type)) throw new EditorBridgeError(`'type' must be one of ${ingredientTypeValues.join(', ')}.`)
      const images = await copyImages(projectId, optionalStringList(rawArgs, 'image_paths'))
      const ingredient = createIngredient({ type, name: args.string('name'), ...ingredientEdit(args, rawArgs), images })
      saveProject(projects, projectId, (project) => addIngredient(project, ingredient))
      return { ingredient_id: ingredient.id, images: images.length }
    }
    case 'update_ingredient': {
      const projectId = args.string('project_id')
      const ingredientId = args.string('ingredient_id')
      const changes = ingredientEdit(args, rawArgs)
      const type = args.optionalString('type')
      if (type !== undefined) {
        if (!isIngredientType(type)) throw new EditorBridgeError(`'type' must be one of ${ingredientTypeValues.join(', ')}.`)
        changes.type = type
      }
      const name = args.optionalString('name')
      if (name !== undefined) changes.name = name
      saveProject(projects, projectId, (project) => updateIngredient(project, ingredientId, changes))
      return { ingredient_id: ingredientId }
    }
    case 'add_ingredient_images': {
      const projectId = args.string('project_id')
      const ingredientId = args.string('ingredient_id')
      findIngredient(requireProject(projectId), ingredientId)
      const images = await copyImages(projectId, args.stringList('image_paths'))
      saveProject(projects, projectId, (project) => addIngredientImages(project, ingredientId, images))
      return { ingredient_id: ingredientId, added: images.length }
    }
    case 'link_ingredient': {
      const projectId = args.string('project_id')
      saveProject(projects, projectId, (project) => linkIngredient(project, args.string('scene_id'), args.string('ingredient_id')))
      return { linked: true }
    }
    case 'unlink_ingredient': {
      const projectId = args.string('project_id')
      saveProject(projects, projectId, (project) => unlinkIngredient(project, args.string('scene_id'), args.string('ingredient_id')))
      return { linked: false }
    }
    case 'set_scene_start_frame': {
      const projectId = args.string('project_id')
      const ingredientId = args.optionalString('ingredient_id') ?? null
      saveProject(projects, projectId, (project) => setStartFrame(project, args.string('scene_id'), ingredientId))
      return { start_frame_ingredient_id: ingredientId }
    }
    case 'storyboard_to_timeline':
      return storyboardToTimeline(projects, args.string('project_id'), args.optionalString('episode_id') ?? null)
    case 'add_episode': {
      const projectId = args.string('project_id')
      let episodeId = ''
      saveProject(projects, projectId, (project) => {
        const added = addEpisode(project, args.optionalString('title'))
        episodeId = added.episodeId
        return added.project
      })
      return { episode_id: episodeId }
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
