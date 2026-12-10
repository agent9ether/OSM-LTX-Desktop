/**
 * OSM: Storyboard logic as pure functions on a project (no React, no IPC), shared by the Storyboard
 * page, the background scene-generation watcher and the MCP editor bridge.
 *
 * A scene's versions are the takes of its video asset (``scene.assetId``). The asset's active take is
 * the scene's current version, the one Play Project and Open in Timeline use.
 */
import {
  createDefaultTimeline,
  sceneDurationValues,
  type Asset,
  type AssetTake,
  type Ingredient,
  type IngredientImage,
  type Project,
  type Scene,
} from '../../types/project-model.ts'
import { insertAssetsToTimeline } from '../editor/editor-actions.ts'
import { getEditorModel, updatedProject } from '../editor/editor-project-bridging.ts'
import { createInitialEditorState } from '../editor/editor-state.ts'

export const STORYBOARD_TIMELINE_NAME = 'Storyboard cut'

export class StoryboardError extends Error {}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`
}

/** The allowed generation length closest to ``seconds``. */
export function snapDuration(seconds: number): number {
  return sceneDurationValues.reduce((best, value) =>
    Math.abs(value - seconds) < Math.abs(best - seconds) ? value : best,
  )
}

export function createScene(fields: Partial<Omit<Scene, 'id' | 'createdAt'>> = {}): Scene {
  return {
    title: fields.title ?? 'New scene',
    act: fields.act ?? '',
    prompt: fields.prompt ?? '',
    dialog: fields.dialog ?? '',
    shotNotes: fields.shotNotes ?? '',
    status: fields.status ?? 'draft',
    duration: snapDuration(fields.duration ?? 5),
    assetId: null,
    pendingGenerationId: null,
    lastError: null,
    ingredientIds: [...(fields.ingredientIds ?? [])],
    startFrameIngredientId: fields.startFrameIngredientId ?? null,
    id: makeId('scene'),
    createdAt: Date.now(),
  }
}

function touched(project: Project, scenes: Scene[], assets: Asset[] = project.assets): Project {
  return { ...project, scenes, assets, updatedAt: Date.now() }
}

export function findScene(project: Project, sceneId: string): Scene {
  const scene = project.scenes.find((candidate) => candidate.id === sceneId)
  if (!scene) throw new StoryboardError(`No scene '${sceneId}' in this project.`)
  return scene
}

/** Insert a scene after ``afterSceneId`` (or at the end). */
export function addScene(project: Project, scene: Scene, afterSceneId?: string | null): Project {
  const scenes = [...project.scenes]
  const index = afterSceneId ? scenes.findIndex((candidate) => candidate.id === afterSceneId) : -1
  scenes.splice(index >= 0 ? index + 1 : scenes.length, 0, scene)
  return touched(project, scenes)
}

export type SceneEdit = Partial<Pick<Scene, 'title' | 'act' | 'prompt' | 'dialog' | 'shotNotes' | 'status' | 'duration'>>

export function updateScene(project: Project, sceneId: string, edit: SceneEdit): Project {
  findScene(project, sceneId)
  const patch = edit.duration === undefined ? edit : { ...edit, duration: snapDuration(edit.duration) }
  return touched(project, project.scenes.map((scene) => (scene.id === sceneId ? { ...scene, ...patch } : scene)))
}

/** Remove a scene. Its video asset and takes stay in the project's assets. */
export function deleteScene(project: Project, sceneId: string): Project {
  findScene(project, sceneId)
  return touched(project, project.scenes.filter((scene) => scene.id !== sceneId))
}

/** Move a scene to position ``toIndex`` (clamped). */
export function moveScene(project: Project, sceneId: string, toIndex: number): Project {
  const from = project.scenes.findIndex((scene) => scene.id === sceneId)
  if (from < 0) throw new StoryboardError(`No scene '${sceneId}' in this project.`)
  const scenes = [...project.scenes]
  const [scene] = scenes.splice(from, 1)
  scenes.splice(Math.max(0, Math.min(toIndex, scenes.length)), 0, scene)
  return touched(project, scenes)
}

/** A copy of the scene's text right after it, without its versions. */
export function duplicateScene(project: Project, sceneId: string): Project {
  const source = findScene(project, sceneId)
  const copy = createScene({ ...source, title: `${source.title} (copy)` })
  return addScene(project, copy, sceneId)
}

// ---- versions -------------------------------------------------------------------------------

export interface SceneVersion {
  index: number
  take: AssetTake
  current: boolean
}

export function sceneAsset(project: Project, scene: Scene): Asset | null {
  return scene.assetId ? (project.assets.find((asset) => asset.id === scene.assetId) ?? null) : null
}

export function sceneVersions(project: Project, scene: Scene): SceneVersion[] {
  const asset = sceneAsset(project, scene)
  if (!asset) return []
  const takes: AssetTake[] = asset.takes ?? [{
    path: asset.path,
    bigThumbnailPath: asset.bigThumbnailPath,
    smallThumbnailPath: asset.smallThumbnailPath,
    width: asset.width,
    height: asset.height,
    createdAt: asset.createdAt,
  }]
  const active = asset.activeTakeIndex ?? takes.length - 1
  return takes.map((take, index) => ({ index, take, current: index === active }))
}

export function currentVersion(project: Project, scene: Scene): AssetTake | null {
  return sceneVersions(project, scene).find((version) => version.current)?.take ?? null
}

/** Use version ``index`` as the scene's current one. */
export function setCurrentVersion(project: Project, sceneId: string, index: number): Project {
  const scene = findScene(project, sceneId)
  const versions = sceneVersions(project, scene)
  const chosen = versions[index]
  if (!chosen) throw new StoryboardError(`Scene '${scene.title}' has no version ${index + 1}.`)
  return touched(project, project.scenes, project.assets.map((asset) => {
    if (asset.id !== scene.assetId) return asset
    return {
      ...asset,
      takes: versions.map((version) => version.take),
      activeTakeIndex: index,
      path: chosen.take.path,
      bigThumbnailPath: chosen.take.bigThumbnailPath,
      smallThumbnailPath: chosen.take.smallThumbnailPath,
      width: chosen.take.width,
      height: chosen.take.height,
    }
  }))
}

/**
 * A finished generation becomes the scene's newest version and its current one. The first version
 * creates the scene's video asset. ``generationId`` must be the scene's pending generation, so a
 * late result for a cancelled or replaced job is not attached.
 */
export function attachVersion(
  project: Project,
  sceneId: string,
  generationId: string,
  take: AssetTake,
  duration: number,
): Project {
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId !== generationId) return project
  const existing = sceneAsset(project, scene)
  let assets: Asset[]
  let assetId: string
  if (existing) {
    assetId = existing.id
    const takes = [...sceneVersions(project, scene).map((version) => version.take), take]
    assets = project.assets.map((asset) => asset.id !== assetId ? asset : {
      ...asset,
      takes,
      activeTakeIndex: takes.length - 1,
      path: take.path,
      bigThumbnailPath: take.bigThumbnailPath,
      smallThumbnailPath: take.smallThumbnailPath,
      width: take.width,
      height: take.height,
      duration,
      prompt: scene.title,
    })
  } else {
    assetId = makeId('asset')
    const asset: Asset = {
      id: assetId,
      type: 'video',
      path: take.path,
      bigThumbnailPath: take.bigThumbnailPath,
      smallThumbnailPath: take.smallThumbnailPath,
      width: take.width,
      height: take.height,
      prompt: scene.title,
      resolution: 'storyboard',
      duration,
      createdAt: take.createdAt,
      takes: [take],
      activeTakeIndex: 0,
    }
    assets = [asset, ...project.assets]
  }
  const scenes = project.scenes.map((candidate) => candidate.id !== sceneId ? candidate : {
    ...candidate,
    assetId,
    pendingGenerationId: null,
    lastError: null,
    status: candidate.status === 'regenerate' ? 'draft' as const : candidate.status,
  })
  return touched(project, scenes, assets)
}

export function markGenerationStarted(project: Project, sceneId: string, generationId: string): Project {
  findScene(project, sceneId)
  return touched(project, project.scenes.map((scene) =>
    scene.id === sceneId ? { ...scene, pendingGenerationId: generationId, lastError: null } : scene,
  ))
}

export function markGenerationFailed(project: Project, sceneId: string, generationId: string, error: string): Project {
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId !== generationId) return project
  return touched(project, project.scenes.map((candidate) =>
    candidate.id === sceneId ? { ...candidate, pendingGenerationId: null, lastError: error } : candidate,
  ))
}

// ---- generation -----------------------------------------------------------------------------

/**
 * The text sent to the video model: the prompt, then the linked ingredients' prompt snippets (so a
 * character or location looks the same in every scene), then the dialog as spoken lines.
 */
export function scenePrompt(scene: Scene, ingredients: readonly Ingredient[] = []): string {
  const prompt = scene.prompt.trim()
  const dialog = scene.dialog.trim()
  if (!prompt) throw new StoryboardError(`Scene '${scene.title}' has no prompt yet.`)
  const details = scene.ingredientIds
    .map((id) => ingredients.find((ingredient) => ingredient.id === id))
    .filter((ingredient): ingredient is Ingredient => ingredient !== undefined && ingredient.promptSnippet.trim() !== '')
    .map((ingredient) => {
      const snippet = ingredient.promptSnippet.trim()
      // Each entry ends a sentence, so the next ingredient's name does not run into this snippet.
      return `${ingredient.name} (${ingredient.type}): ${/[.!?]$/.test(snippet) ? snippet : `${snippet}.`}`
    })
  const parts = [prompt]
  if (details.length) parts.push(`Details: ${details.join(' ')}`)
  if (dialog) parts.push(`Dialogue: ${dialog}`)
  return parts.join('\n\n')
}

/** The image a scene starts from (its start-frame ingredient's main image), or null for text-to-video. */
export function sceneStartImage(project: Project, scene: Scene): IngredientImage | null {
  if (!scene.startFrameIngredientId) return null
  const ingredient = project.ingredients.find((candidate) => candidate.id === scene.startFrameIngredientId)
  if (!ingredient) return null
  return ingredient.images[ingredient.mainImageIndex] ?? ingredient.images[0] ?? null
}

// ---- timeline -------------------------------------------------------------------------------

/**
 * A new timeline with every scene's current version in scene order on V1 (and its sound on A1). Scenes
 * without a version are skipped and listed. Existing timelines are left as they are.
 */
export function buildStoryboardTimeline(project: Project): { project: Project; timelineId: string; skipped: string[] } {
  const existingNames = new Set(project.timelines.map((timeline) => timeline.name))
  let name = STORYBOARD_TIMELINE_NAME
  for (let n = 2; existingNames.has(name); n += 1) name = `${STORYBOARD_TIMELINE_NAME} ${n}`
  const timeline = createDefaultTimeline(name)

  const assets: Asset[] = []
  const skipped: string[] = []
  for (const scene of project.scenes) {
    const asset = sceneAsset(project, scene)
    if (asset) assets.push(asset)
    else skipped.push(scene.title)
  }
  if (assets.length === 0) throw new StoryboardError('No scene has a generated version yet. Generate scenes first.')

  const withTimeline: Project = { ...project, timelines: [...project.timelines, timeline], activeTimelineId: timeline.id }
  const state = insertAssetsToTimeline(createInitialEditorState(getEditorModel(withTimeline)), { assets, trackIndex: 0, startTime: 0 })
  return { project: updatedProject(withTimeline, state.editorModel), timelineId: timeline.id, skipped }
}
