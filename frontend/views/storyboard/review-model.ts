/**
 * OSM: Review logic as pure functions on a project (no React, no IPC), shared by the Review tab and the
 * MCP editor bridge. Comments and version verdicts belong to a scene; every change is also written to
 * the scene's history (``scene.events``).
 */
import {
  sceneTransitionValues,
  versionVerdictValues,
  type Project,
  type Scene,
  type SceneTransition,
  type VersionVerdict,
} from '../../types/project-model.ts'
import { StoryboardError, findScene, sceneAsset, sceneVersions, withEvent } from './storyboard-model.ts'

export { MAX_SCENE_EVENTS, withEvent } from './storyboard-model.ts'

export const VERDICT_LABEL: Record<VersionVerdict, string> = {
  draft: 'Draft',
  'in-review': 'In Review',
  approved: 'Approved',
  rejected: 'Rejected',
}

export const TRANSITION_LABEL: Record<SceneTransition, string> = {
  cut: 'Cut',
  dissolve: 'Cross Dissolve',
  'fade-black': 'Fade (black)',
  'fade-white': 'Fade (white)',
}

function makeId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`
}

function mapScene(project: Project, sceneId: string, change: (scene: Scene) => Scene): Project {
  findScene(project, sceneId)
  return {
    ...project,
    scenes: project.scenes.map((scene) => (scene.id === sceneId ? change(scene) : scene)),
    updatedAt: Date.now(),
  }
}

// ---- comments -------------------------------------------------------------------------------

export function addComment(
  project: Project,
  sceneId: string,
  text: string,
  options: { author?: string; at?: number | null } = {},
): { project: Project; commentId: string } {
  const body = text.trim()
  if (!body) throw new StoryboardError('A comment needs some text.')
  if (options.at !== undefined && options.at !== null && (!Number.isFinite(options.at) || options.at < 0)) {
    throw new StoryboardError("A comment's time must be zero or more seconds.")
  }
  const commentId = makeId('comment')
  const author = options.author?.trim() || 'You'
  const next = mapScene(project, sceneId, (scene) => withEvent({
    ...scene,
    comments: [...scene.comments, { id: commentId, text: body, author, at: options.at ?? null, resolved: false, createdAt: Date.now() }],
  }, `${author} commented`))
  return { project: next, commentId }
}

export function setCommentResolved(project: Project, sceneId: string, commentId: string, resolved: boolean): Project {
  return mapScene(project, sceneId, (scene) => {
    if (!scene.comments.some((comment) => comment.id === commentId)) {
      throw new StoryboardError(`No comment '${commentId}' on scene '${scene.title}'.`)
    }
    return withEvent({
      ...scene,
      comments: scene.comments.map((comment) => (comment.id === commentId ? { ...comment, resolved } : comment)),
    }, resolved ? 'Comment resolved' : 'Comment reopened')
  })
}

export function deleteComment(project: Project, sceneId: string, commentId: string): Project {
  return mapScene(project, sceneId, (scene) => ({
    ...scene,
    comments: scene.comments.filter((comment) => comment.id !== commentId),
  }))
}

export function openComments(scene: Scene): number {
  return scene.comments.filter((comment) => !comment.resolved).length
}

// ---- version verdicts -----------------------------------------------------------------------

export function isVerdict(value: string): value is VersionVerdict {
  return (versionVerdictValues as readonly string[]).includes(value)
}

/** The verdict of a scene's version (by its file), Draft when none was given. */
export function versionVerdict(scene: Scene, path: string): VersionVerdict {
  return scene.versionReviews.find((review) => review.path === path)?.verdict ?? 'draft'
}

export function versionNote(scene: Scene, path: string): string {
  return scene.versionReviews.find((review) => review.path === path)?.note ?? ''
}

/** Give version ``index`` (0-based) a verdict and optional note. */
export function setVersionVerdict(
  project: Project,
  sceneId: string,
  index: number,
  verdict: VersionVerdict,
  note?: string,
): Project {
  const scene = findScene(project, sceneId)
  const version = sceneVersions(project, scene)[index]
  if (!version) throw new StoryboardError(`Scene '${scene.title}' has no version ${index + 1}.`)
  const path = version.take.path
  const kept = scene.versionReviews.filter((review) => review.path !== path)
  const previousNote = versionNote(scene, path)
  return mapScene(project, sceneId, (current) => withEvent({
    ...current,
    versionReviews: [...kept, { path, verdict, note: note ?? previousNote, updatedAt: Date.now() }],
  }, `Version ${index + 1} marked ${VERDICT_LABEL[verdict]}`))
}

// ---- transitions ----------------------------------------------------------------------------

export function isTransition(value: string): value is SceneTransition {
  return (sceneTransitionValues as readonly string[]).includes(value)
}

export function setSceneTransition(project: Project, sceneId: string, transition: SceneTransition): Project {
  return mapScene(project, sceneId, (scene) => scene.transition === transition
    ? scene
    : withEvent({ ...scene, transition }, `Transition set to ${TRANSITION_LABEL[transition]}`))
}

// ---- the cut --------------------------------------------------------------------------------

export interface SceneRange {
  scene: Scene
  number: number
  start: number
  end: number
}

/** Each scene's place in the cut: its current version's length, else its planned length. */
export function sceneRanges(project: Project): SceneRange[] {
  let cursor = 0
  return project.scenes.map((scene, index) => {
    const asset = sceneAsset(project, scene)
    const length = asset?.duration && asset.duration > 0 ? asset.duration : scene.duration
    const range = { scene, number: index + 1, start: cursor, end: cursor + length }
    cursor += length
    return range
  })
}

/** The scene playing at ``seconds`` into the cut (the last one past the end). */
export function sceneAt(project: Project, seconds: number): SceneRange | null {
  const ranges = sceneRanges(project)
  return ranges.find((range) => seconds < range.end) ?? ranges.at(-1) ?? null
}
