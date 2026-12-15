/**
 * OSM: storyboard scenes rendered with a ComfyUI video model (Wan, H3) instead of OSM's LTX.
 * Pure rules: which model a scene uses, and what it sends (start frame, references, size, length).
 */
import type { ComfyVideoChoice, Project, Scene } from '../../types/project-model'
import type { VideoFamilyDefaults } from '../home/video-studio-model'
import { clampSeconds, videoSize } from '../home/video-studio-model'
import { StoryboardError, sceneGenerationMode } from './storyboard-model'

/** The ComfyUI model a scene renders with: its own choice, else the storyboard's. Null: OSM's LTX. */
export function sceneVideoModel(project: Project, scene: Scene): ComfyVideoChoice | null {
  return scene.videoModel ?? project.storyboard.videoModel ?? null
}

const PORTRAIT_ASPECTS = new Set(['9:16', '4:5', '2:3', '3:4'])

export interface ComfySceneInputs {
  startFrame: string | null
  references: string[]
  width: number
  height: number
  durationSeconds: number
}

/**
 * What a scene sends to a ComfyUI video model. ``startFramePath`` is a frame the caller supplies
 * (e.g. from a shot image); otherwise the scene's start-frame ingredient is used. H3 takes the
 * linked ingredients' main images as references (faces, places), up to three.
 */
export function comfySceneInputs(
  project: Project,
  scene: Scene,
  defaults: VideoFamilyDefaults,
  startFramePath?: string,
  maxReferences = 3,
): ComfySceneInputs {
  const mode = sceneGenerationMode(project, scene)
  const start = startFramePath ?? (mode.kind === 'start-frame' ? mode.image.path : null)
  if (defaults.startFrame === 'required' && start === null) {
    throw new StoryboardError(`${defaults.label} starts from an image: set the scene's start frame, or pick a text-to-video model.`)
  }
  if (defaults.startFrame === 'none' && start !== null) {
    throw new StoryboardError(`${defaults.label} makes video from text only: remove the scene's start frame, or pick an image-to-video model.`)
  }
  const references: string[] = []
  if (defaults.references !== 'none') {
    const linked = scene.ingredientIds
      .flatMap((id) => project.ingredients.filter((ingredient) => ingredient.id === id))
      .flatMap((ingredient) => {
        const image = ingredient.images[ingredient.mainImageIndex] ?? ingredient.images[0]
        return image ? [image.path] : []
      })
    for (const path of linked) {
      if (references.length < maxReferences && path !== start && !references.includes(path)) references.push(path)
    }
    if (defaults.references === 'required' && references.length === 0 && start === null) {
      throw new StoryboardError(`${defaults.label} needs a reference image: link an ingredient with an image to the scene.`)
    }
  }
  const orientation = PORTRAIT_ASPECTS.has(project.storyboard.aspectRatio) ? 'portrait' : 'landscape'
  const size = videoSize(defaults, orientation)
  return {
    startFrame: start,
    references,
    width: size.width,
    height: size.height,
    durationSeconds: clampSeconds(scene.duration, defaults),
  }
}
