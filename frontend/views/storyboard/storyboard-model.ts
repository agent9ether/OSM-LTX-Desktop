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
  type TimelineClip,
} from '../../types/project-model.ts'
import { insertAssetsToTimeline } from '../editor/editor-actions.ts'
import { getEditorModel, updatedProject } from '../editor/editor-project-bridging.ts'
import { createInitialEditorState, type EditorModel } from '../editor/editor-state.ts'

export const STORYBOARD_TIMELINE_NAME = 'Storyboard cut'

export class StoryboardError extends Error {}

/** A scene keeps its newest history events up to this many. */
export const MAX_SCENE_EVENTS = 200

/** ``scene`` with ``text`` appended to its history (oldest dropped past the cap). */
export function withEvent(scene: Scene, text: string): Scene {
  return { ...scene, events: [...scene.events, { at: Date.now(), text }].slice(-MAX_SCENE_EVENTS) }
}

const STATUS_WORD: Record<Scene['status'], string> = {
  draft: 'Draft',
  'needs-edit': 'Needs Edit',
  approved: 'Approved',
  regenerate: 'Regenerate',
}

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
    // A duplicate starts its own review: no comments, verdicts or history are copied.
    comments: [],
    versionReviews: [],
    events: [],
    transition: fields.transition ?? 'cut',
    videoModel: fields.videoModel ?? null,
    episodeId: fields.episodeId ?? null,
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

export type SceneEdit = Partial<Pick<Scene, 'title' | 'act' | 'prompt' | 'dialog' | 'shotNotes' | 'status' | 'duration' | 'videoModel'>>

export function updateScene(project: Project, sceneId: string, edit: SceneEdit): Project {
  findScene(project, sceneId)
  const patch = edit.duration === undefined ? edit : { ...edit, duration: snapDuration(edit.duration) }
  return touched(project, project.scenes.map((scene) => {
    if (scene.id !== sceneId) return scene
    let next: Scene = { ...scene, ...patch }
    if (patch.status !== undefined && patch.status !== scene.status) {
      next = withEvent(next, `Status: ${STATUS_WORD[scene.status]} → ${STATUS_WORD[patch.status]}`)
    }
    const changed = (['prompt', 'dialog', 'shotNotes'] as const).filter((field) => patch[field] !== undefined && patch[field] !== scene[field])
    if (changed.length) {
      const words: Record<(typeof changed)[number], string> = { prompt: 'Prompt', dialog: 'Dialog', shotNotes: 'Shot notes' }
      next = withEvent(next, `${changed.map((field) => words[field]).join(', ')} edited`)
    }
    return next
  }))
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
  const scenes = project.scenes.map((candidate) => (
    candidate.id === sceneId ? withEvent(candidate, `Version ${index + 1} made current`) : candidate
  ))
  return touched(project, scenes, project.assets.map((asset) => {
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
  return withNewVersion(project, scene, take, duration, (count) => `Version ${count} generated`, {
    pendingGenerationId: null,
    lastError: null,
    status: scene.status === 'regenerate' ? 'draft' : scene.status,
  })
}

/**
 * OSM: a video made elsewhere (uploaded, or picked by the assistant) becomes the scene's newest,
 * current version; earlier versions are kept. A file the scene already has as a version is not added
 * twice. Refused while the scene is generating, so the finished job does not land on top of it.
 */
export function addVideoVersion(project: Project, sceneId: string, take: AssetTake, duration: number, event: string): Project {
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId) throw new StoryboardError(`Wait for '${scene.title}' to finish generating before adding a video.`)
  if (sceneVersions(project, scene).some((version) => version.take.path === take.path)) return project
  return withNewVersion(project, scene, take, duration, (count) => `${event} as version ${count}`, {})
}

function withNewVersion(
  project: Project,
  scene: Scene,
  take: AssetTake,
  duration: number,
  event: (versionCount: number) => string,
  sceneChanges: Partial<Scene>,
): Project {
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
  const versionCount = assets.find((asset) => asset.id === assetId)?.takes?.length ?? 1
  const scenes = project.scenes.map((candidate) => candidate.id !== scene.id ? candidate : withEvent({
    ...candidate,
    ...sceneChanges,
    assetId,
  }, event(versionCount)))
  return touched(project, scenes, assets)
}

export function markGenerationStarted(project: Project, sceneId: string, generationId: string): Project {
  findScene(project, sceneId)
  return touched(project, project.scenes.map((scene) =>
    scene.id === sceneId ? withEvent({ ...scene, pendingGenerationId: generationId, lastError: null }, 'Generation queued') : scene,
  ))
}

export function markGenerationFailed(project: Project, sceneId: string, generationId: string, error: string): Project {
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId !== generationId) return project
  return touched(project, project.scenes.map((candidate) =>
    candidate.id === sceneId ? withEvent({ ...candidate, pendingGenerationId: null, lastError: error }, `Generation failed: ${error}`) : candidate,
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

const SHEET_ORDER: readonly Ingredient['type'][] = ['character', 'wardrobe', 'prop', 'vehicle', 'location', 'style']

/** The Ingredients IC-LoRA takes at most this many reference images. */
export const INGREDIENTS_MAX_IMAGES = 10
/** The Ingredients IC-LoRA strength its recipe is tuned for (Home default). */
export const INGREDIENTS_DEFAULT_STRENGTH = 1.35

export interface SceneReference {
  ingredient: Ingredient
  image: IngredientImage
}

/**
 * How a scene generates:
 * - ``start-frame``: image-to-video from the start-frame ingredient's main image;
 * - ``ingredients``: the Ingredients IC-LoRA with the main image of each linked ingredient that has one
 *   (up to 10), so characters, props and places keep their look;
 * - ``text``: text-to-video.
 */
export type SceneGenerationMode =
  | { kind: 'start-frame'; image: IngredientImage }
  | { kind: 'ingredients'; references: SceneReference[]; strength: number }
  | { kind: 'text' }

export function sceneGenerationMode(project: Project, scene: Scene): SceneGenerationMode {
  const start = sceneStartImage(project, scene)
  if (start) return { kind: 'start-frame', image: start }
  const references = scene.ingredientIds
    .flatMap((id) => project.ingredients.filter((ingredient) => ingredient.id === id))
    .flatMap((ingredient) => {
      const image = ingredient.images[ingredient.mainImageIndex] ?? ingredient.images[0]
      return image ? [{ ingredient, image }] : []
    })
    // Characters first, settings and styles last, as in the recipe's own sheets: with the setting
    // first the LoRA showed the sheet or drew its labels as text in testing.
    .sort((a, b) => SHEET_ORDER.indexOf(a.ingredient.type) - SHEET_ORDER.indexOf(b.ingredient.type))
    .slice(0, INGREDIENTS_MAX_IMAGES)
  if (references.length === 0) return { kind: 'text' }
  // One LoRA strength per job: the strongest any linked ingredient asks for.
  const strength = Math.max(...references.map(({ ingredient }) => ingredient.strength))
  return { kind: 'ingredients', references, strength }
}

/** The Ingredients sheet's word for each ingredient type (the recipe's own prompts say "Setting"). */
const SHEET_ROLE: Record<Ingredient['type'], string> = {
  character: 'Character',
  prop: 'Prop',
  wardrobe: 'Wardrobe',
  location: 'Setting',
  vehicle: 'Vehicle',
  style: 'Style',
}

/**
 * Where each image lands on the backend's reference sheet, as the recipe's prompts name it ("Top Row
 * Left", "Right", ...), by input index. Mirrors ``layout_panels`` / ``_rows`` in
 * backend/services/features/video/reference_sheet.py: panels are placed widest first, in rows of about
 * equal total aspect, ``round(sqrt(sum of aspects / canvas aspect))`` rows.
 */
export function sheetPanelPositions(imageAspects: readonly number[], canvasAspect: number): string[] {
  const count = imageAspects.length
  if (count === 0) return []
  const order = imageAspects.map((aspect, index) => ({ aspect, index })).sort((a, b) => b.aspect - a.aspect)
  const ordered = order.map(({ aspect }) => aspect)
  const total = ordered.reduce((sum, aspect) => sum + aspect, 0)
  const rowCount = Math.max(1, Math.min(count, Math.floor(Math.sqrt(total / canvasAspect) + 0.5)))
  const target = total / rowCount
  const rows: [number, number][] = []
  let start = 0
  for (let row = 0; row < rowCount; row += 1) {
    let end = count
    if (row < rowCount - 1) {
      let running = 0
      let bestDiff = Infinity
      for (let stop = start + 1; stop <= count - (rowCount - row - 1); stop += 1) {
        running += ordered[stop - 1]
        if (Math.abs(target - running) < bestDiff) {
          bestDiff = Math.abs(target - running)
          end = stop
        }
      }
    }
    rows.push([start, end])
    start = end
  }
  const rowNames = rowCount === 1 ? [''] : rowCount === 2 ? ['Top Row', 'Bottom Row'] : rows.map((_, row) => (
    row === 0 ? 'Top Row' : row === rowCount - 1 ? 'Bottom Row' : rowCount === 3 ? 'Middle Row' : `Row ${row + 1}`
  ))
  const positions: string[] = new Array<string>(count)
  rows.forEach(([rowStart, rowEnd], row) => {
    const size = rowEnd - rowStart
    for (let slot = 0; slot < size; slot += 1) {
      const place = size === 1 ? '' : size === 2 ? ['Left', 'Right'][slot] : size === 3 ? ['Left', 'Center', 'Right'][slot] : `Panel ${slot + 1}`
      positions[order[rowStart + slot].index] = [rowNames[row], place].filter(Boolean).join(' ') || 'Panel'
    }
  })
  return positions
}

function aspectOf(text: string): number {
  const [w, h] = text.split(':').map(Number)
  return w > 0 && h > 0 ? w / h : 16 / 9
}

/**
 * The Ingredients IC-LoRA prompt, in the recipe's own form: "Reference sheet:" describing each panel by
 * its position and role (no names: the model would draw a name as on-screen text), then "Generated
 * video:" with the scene prompt, then the dialog.
 */
export function ingredientsSheetPrompt(scene: Scene, references: readonly SceneReference[], canvasAspectRatio = '16:9'): string {
  const prompt = scene.prompt.trim()
  if (!prompt) throw new StoryboardError(`Scene '${scene.title}' has no prompt yet.`)
  const positions = sheetPanelPositions(
    references.map(({ image }) => (image.width && image.height ? image.width / image.height : 16 / 9)),
    aspectOf(canvasAspectRatio),
  )
  const panels = references.map(({ ingredient }, index) => {
    const snippet = ingredient.promptSnippet.trim() || ingredient.description.trim() || INGREDIENT_ROLE_FALLBACK
    const sentence = /[.!?]$/.test(snippet) ? snippet : `${snippet}.`
    return `${positions[index]} (${SHEET_ROLE[ingredient.type]}): ${sentence}`
  })
  // Spoken lines go inside the scene, as the recipe's prompts write them: a separate "Dialogue:"
  // section made the LoRA show the sheet or draw text in testing.
  const spoken = spokenLines(scene.dialog)
  const scenePart = /[.!?]$/.test(prompt) ? prompt : `${prompt}.`
  return [`Reference sheet: ${panels.join(' ')}`, `Generated video: ${spoken ? `${scenePart} ${spoken}` : scenePart}`].join('\n\n')
}

const INGREDIENT_ROLE_FALLBACK = 'as shown in the reference image'

/** ``Jonas: "You're late."`` lines as ``Jonas says: "You're late."`` sentences; other lines are quoted. */
export function spokenLines(dialog: string): string {
  return dialog
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const match = /^([^:"]{1,40}):\s*(.+)$/.exec(line)
      if (!match) return /^".*"$/.test(line) ? `Someone says: ${line}` : `Someone says: "${line}"`
      const words = match[2].trim()
      return `${match[1].trim()} says: ${/^".*"$/.test(words) ? words : `"${words}"`}`
    })
    .join(' ')
}

// ---- timeline -------------------------------------------------------------------------------

/**
 * A new timeline with every scene's current version in scene order on V1 (and its sound on A1). Scenes
 * without a version are skipped and listed. Existing timelines are left as they are.
 */
export function buildStoryboardTimeline(project: Project, episodeId: string | null = null): { project: Project; timelineId: string; skipped: string[] } {
  // OSM: one episode's cut, named after it; null: every scene.
  const episode = episodeId === null ? null : project.episodes.find((candidate) => candidate.id === episodeId)
  if (episodeId !== null && !episode) throw new StoryboardError(`No episode '${episodeId}' in this project.`)
  const scenes = episode ? project.scenes.filter((scene) => scene.episodeId === episode.id) : project.scenes
  const baseName = episode ? `${STORYBOARD_TIMELINE_NAME} — ${episode.title}` : STORYBOARD_TIMELINE_NAME
  const existingNames = new Set(project.timelines.map((timeline) => timeline.name))
  let name = baseName
  for (let n = 2; existingNames.has(name); n += 1) name = `${baseName} ${n}`
  const timeline = createDefaultTimeline(name)

  const assets: Asset[] = []
  const placed: Scene[] = []
  const skipped: string[] = []
  for (const scene of scenes) {
    const asset = sceneAsset(project, scene)
    if (asset) {
      assets.push(asset)
      placed.push(scene)
    } else {
      skipped.push(scene.title)
    }
  }
  if (assets.length === 0) throw new StoryboardError('No scene has a generated version yet. Generate scenes first.')

  const withTimeline: Project = { ...project, timelines: [...project.timelines, timeline], activeTimelineId: timeline.id }
  const state = insertAssetsToTimeline(createInitialEditorState(getEditorModel(withTimeline)), { assets, trackIndex: 0, startTime: 0 })
  const model = withSceneTransitions(state.editorModel, timeline.id, placed, project.storyboard.fadeOut)
  return { project: updatedProject(withTimeline, model), timelineId: timeline.id, skipped }
}

/** Seconds a storyboard transition lasts on the timeline. */
export const SCENE_TRANSITION_SECONDS = 0.5

const EDITOR_FADE: Record<'fade-black' | 'fade-white', 'fade-to-black' | 'fade-to-white'> = {
  'fade-black': 'fade-to-black',
  'fade-white': 'fade-to-white',
}

/**
 * Set the picture clips' transitions from each scene's ``transition`` (how it starts after the previous
 * scene): a dissolve or a fade joins the two clips; the first scene can fade in; ``fadeOut`` fades the
 * last one out to black. ``placed`` are the scenes in the timeline, in order, one picture clip each.
 */
function withSceneTransitions(model: EditorModel, timelineId: string, placed: Scene[], fadeOut: boolean): EditorModel {
  return {
    ...model,
    timelines: model.timelines.map((timeline) => {
      if (timeline.id !== timelineId) return timeline
      const pictures = timeline.clips
        .filter((clip) => clip.trackIndex === 0 && clip.type !== 'audio')
        .sort((a, b) => a.startTime - b.startTime)
      const changes = new Map<string, Partial<TimelineClip>>()
      const set = (clipId: string, patch: Partial<TimelineClip>) => changes.set(clipId, { ...changes.get(clipId), ...patch })
      pictures.forEach((clip, index) => {
        const transition = placed[index]?.transition ?? 'cut'
        if (transition === 'cut') return
        const previous = pictures[index - 1]
        if (transition === 'dissolve') {
          if (!previous) return // nothing to dissolve from: the film simply starts
          set(previous.id, { transitionOut: { type: 'dissolve', duration: SCENE_TRANSITION_SECONDS } })
          set(clip.id, { transitionIn: { type: 'dissolve', duration: SCENE_TRANSITION_SECONDS } })
          return
        }
        const fade = { type: EDITOR_FADE[transition], duration: SCENE_TRANSITION_SECONDS }
        if (previous) set(previous.id, { transitionOut: fade })
        set(clip.id, { transitionIn: fade })
      })
      const last = pictures.at(-1)
      if (fadeOut && last) set(last.id, { transitionOut: { type: 'fade-to-black', duration: SCENE_TRANSITION_SECONDS } })
      return { ...timeline, clips: timeline.clips.map((clip) => ({ ...clip, ...changes.get(clip.id) })) }
    }),
  }
}
