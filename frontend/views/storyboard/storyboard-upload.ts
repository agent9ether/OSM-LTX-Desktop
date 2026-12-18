/**
 * OSM: putting your own files on the storyboard: a video as a scene's next version, an image as a
 * scene's start frame, or several videos as new scenes.
 *
 * Every file is copied into the project first; only when all copies succeed is the storyboard changed,
 * so a failed copy changes nothing. Each upload returns the change to apply to the latest project.
 */
import type { AssetTake, IngredientImage, Project } from '../../types/project-model'
import { addIngredient, createIngredient, setStartFrame } from '../ingredients/ingredients-model'
import { StoryboardError, addVideoVersion, createScene } from './storyboard-model'
import { addSceneToEpisode } from './episodes-model'

export const VIDEO_EXTENSIONS = ['mp4', 'mov', 'webm', 'mkv', 'avi', 'm4v'] as const
export const IMAGE_EXTENSIONS = ['png', 'jpg', 'jpeg', 'webp', 'bmp'] as const

export interface CopiedFile {
  path: string
  bigThumbnailPath?: string
  smallThumbnailPath?: string
  width?: number
  height?: number
}

/** What an upload needs from the app; tests pass fakes. */
export interface UploadDeps {
  copy: (path: string, kind: 'video' | 'image') => Promise<CopiedFile | null>
  /** Seconds of a copied video. */
  duration: (path: string) => Promise<number>
  now?: () => number
}

export type ProjectChange = (project: Project) => Project

function extension(path: string): string {
  return path.split('.').pop()?.toLowerCase() ?? ''
}

function fileName(path: string): string {
  return path.split(/[\\/]/).pop() ?? path
}

function stem(path: string): string {
  return fileName(path).replace(/\.[^.]+$/, '')
}

function requireKind(path: string, kind: 'video' | 'image'): void {
  const allowed: readonly string[] = kind === 'video' ? VIDEO_EXTENSIONS : IMAGE_EXTENSIONS
  if (!allowed.includes(extension(path))) {
    throw new StoryboardError(`'${fileName(path)}' is not ${kind === 'video' ? 'a video' : 'an image'} file.`)
  }
}

async function copied(path: string, kind: 'video' | 'image', deps: UploadDeps): Promise<CopiedFile> {
  const file = await deps.copy(path, kind)
  if (!file) throw new StoryboardError(`Could not copy '${fileName(path)}' into the project. Check that the file exists.`)
  return file
}

async function videoTake(path: string, deps: UploadDeps): Promise<{ take: AssetTake; duration: number }> {
  const file = await copied(path, 'video', deps)
  const duration = await deps.duration(file.path)
  return { take: { ...file, createdAt: (deps.now ?? Date.now)() }, duration }
}

/** A video file becomes the scene's newest, current version. */
export async function uploadSceneVersion(sceneId: string, path: string, deps: UploadDeps): Promise<ProjectChange> {
  requireKind(path, 'video')
  const { take, duration } = await videoTake(path, deps)
  return (project) => addVideoVersion(project, sceneId, take, duration, `Uploaded ${fileName(path)}`)
}

/** An image file becomes the scene's start frame, kept as a location ingredient. */
export async function uploadStartImage(sceneId: string, path: string, deps: UploadDeps): Promise<ProjectChange> {
  requireKind(path, 'image')
  const file = await copied(path, 'image', deps)
  const image: IngredientImage = { ...file, createdAt: (deps.now ?? Date.now)() }
  const ingredient = createIngredient({ type: 'location', name: `Start frame: ${stem(path)}`, images: [image] })
  return (project) => setStartFrame(addIngredient(project, ingredient), sceneId, ingredient.id)
}

/** Each video becomes a new scene, in the order given, with the video as version 1: at the end, or after
 * the last scene of ``episodeId`` when given. */
export async function importScenes(paths: readonly string[], deps: UploadDeps, episodeId: string | null = null): Promise<ProjectChange> {
  for (const path of paths) requireKind(path, 'video')
  const takes: { path: string; take: AssetTake; duration: number }[] = []
  for (const path of paths) takes.push({ path, ...(await videoTake(path, deps)) })
  return (project) => takes.reduce((next, { path, take, duration }) => {
    // createScene snaps the length to one the generator can make.
    const scene = createScene({ title: stem(path), duration })
    return addVideoVersion(addSceneToEpisode(next, scene, episodeId), scene.id, take, duration, `Imported ${fileName(path)}`)
  }, project)
}
