/**
 * OSM: generating storyboard scenes through the backend's generation queue.
 *
 * ``queueSceneGeneration`` queues a text-to-video job for a scene and records it on the scene.
 * ``collectFinishedScenes`` (run by SceneGenerationWatcher) attaches each finished job to its scene as
 * a new version, wherever the user is in the app, and records failures on the scene.
 */
import { ApiClient, type ApiRequestBodyOf } from '../../lib/api-client'
import { addVisualAssetToProject } from '../../lib/asset-copy'
import { readProject, readProjectIds } from '../../lib/project-storage'
import type { Asset, AssetTake, Project } from '../../types/project-model'
import { getOpenEditor } from '../editor/editor-bridge-registry'
import {
  StoryboardError,
  attachVersion,
  findScene,
  markGenerationFailed,
  markGenerationStarted,
  scenePrompt,
  ingredientsSheetPrompt,
  sceneGenerationMode,
  snapDuration,
} from './storyboard-model'

export interface StoryboardProjects {
  setProject: (id: string, project: Project) => void
}

type TextToVideoBody = ApiRequestBodyOf<'createTextToVideo'>
type Params = TextToVideoBody['params']

const RESOLUTIONS: readonly Params['resolution'][] = ['270p', '360p', '540p', '720p', '1080p', '1440p', '2160p']
const ASPECTS: readonly Params['aspectRatio'][] = ['21:9', '16:9', '3:2', '4:3', '1:1', '4:5', '9:16']
const FPS: readonly Params['fps'][] = [24, 25, 48, 50]

const FAILURE_TEXT: Record<string, string> = {
  CUDA_OOM: 'The GPU ran out of memory. Try a lower resolution or a shorter scene.',
  JOB_TOO_LARGE: 'This scene is too large for this computer. Try a lower resolution or a shorter scene.',
  LTX_INVALID_API_KEY: 'The LTX API key was rejected.',
  LTX_API_PROMPT_EMBEDDING_FAILED: 'Cloud text encoding failed.',
  INTERRUPTED: 'The generation was interrupted.',
}

async function activeVideoModel(): Promise<Params['model']> {
  const specs = await ApiClient.getGenerateVideoModelSpecs()
  if (!specs.ok) throw new StoryboardError(`Could not read the installed video models: ${specs.error.message}`)
  const downloaded = (specs.data.downloaded_local_models ?? []).map((item) => item.model)
  const active = specs.data.active_offering
  if (active && downloaded.includes(active)) return active
  if (downloaded[0]) return downloaded[0]
  throw new StoryboardError('No local video model is installed. Install one in Settings > Models.')
}

// The Ingredients recipe's own negative prompt. Adding words ("text, labels") made the LoRA fall back to
// showing the reference sheet in testing, so keep it as the recipe has it.
const INGREDIENTS_NEGATIVE_PROMPT = 'split screen grid, reference sheet panels visible, blurry, jittery, distorted'

/** Import local image files as backend assets (the generation API takes asset ids). */
async function importImages(paths: string[]): Promise<string[]> {
  const ids: string[] = []
  for (const path of paths) {
    const imported = await ApiClient.ingestAsset({ path })
    if (!imported.ok) throw new StoryboardError(`Could not use the image ${path.split(/[\\/]/).pop()}: ${imported.error.message}`)
    ids.push(imported.data.id)
  }
  return ids
}

/** Queue a scene's next version. Returns the generation id. */
export async function queueSceneGeneration(projects: StoryboardProjects, projectId: string, sceneId: string, startFramePath?: string): Promise<string> {
  const project = readProject(projectId)
  if (!project) throw new StoryboardError(`No project '${projectId}'.`)
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId) throw new StoryboardError(`Scene '${scene.title}' is already generating.`)
  const settings = project.storyboard
  const mode = sceneGenerationMode(project, scene)
  const model = await activeVideoModel()
  const duration = snapDuration(scene.duration) as Params['duration']
  const resolution = RESOLUTIONS.includes(settings.resolution as Params['resolution']) ? settings.resolution as Params['resolution'] : '540p'
  const aspectRatio = ASPECTS.includes(settings.aspectRatio as Params['aspectRatio']) ? settings.aspectRatio as Params['aspectRatio'] : '16:9'
  const params: Params = {
    prompt: scenePrompt(scene, project.ingredients),
    model,
    duration,
    resolution,
    aspectRatio,
    fps: FPS.includes(settings.fps as Params['fps']) ? settings.fps as Params['fps'] : 24,
    cameraMotion: 'none',
    negativePrompt: '',
    passShape: 'auto',
    promptProvenance: 'typed',
  }
  let created
  const startImage = startFramePath ?? (mode.kind === 'start-frame' ? mode.image.path : undefined)
  if (startImage) {
    // Image-to-video from a supplied shot frame or the start-frame ingredient. The frame keeps the storyboard's
    // aspect ratio; the image is cropped to it.
    const [assetId] = await importImages([startImage])
    created = await ApiClient.createImageToVideo({ contract_version: 1, params, inputs: { startFrame: { assetId } } })
  } else if (mode.kind === 'ingredients') {
    // The Ingredients IC-LoRA keeps each linked ingredient's look from its main image.
    const assetIds = await importImages(mode.references.map(({ image }) => image.path))
    created = await ApiClient.createIcLoraRecipe('ingredients', {
      contract_version: 1,
      inputs: { images: assetIds.map((assetId) => ({ assetId })) },
      params: {
        prompt: ingredientsSheetPrompt(scene, mode.references, aspectRatio),
        negativePrompt: INGREDIENTS_NEGATIVE_PROMPT,
        model,
        duration: duration ?? 5,
        resolution,
        aspectRatio,
        promptProvenance: 'typed',
        scale: mode.strength,
        variantId: model === 'ltx-2.5-fast' ? 'ltx-2.5__ingredients' : 'ltx-2.3__ingredients',
      },
    })
    if (!created.ok && created.error.code === 'IC_LORA_NOT_DOWNLOADED') {
      throw new StoryboardError('This scene uses ingredient images, which need the Ingredients LoRA. Download it in Settings > Models (or set a start frame instead).')
    }
  } else {
    created = await ApiClient.createTextToVideo({ contract_version: 1, params })
  }
  if (!created.ok) throw new StoryboardError(created.error.message)
  const latest = readProject(projectId) ?? project
  projects.setProject(projectId, markGenerationStarted(latest, sceneId, created.data.id))
  return created.data.id
}

/** Put the scene's asset into an open editor too, so its auto-save does not drop the new version. */
function syncOpenEditor(project: Project, assetId: string | null): void {
  const store = assetId ? getOpenEditor(project.id) : undefined
  const asset = project.assets.find((candidate) => candidate.id === assetId)
  if (!store || !asset) return
  store.getState().setStateWithoutHistory((prev) => {
    const others = prev.editorModel.assets.filter((candidate: Asset) => candidate.id !== asset.id)
    return { ...prev, editorModel: { ...prev.editorModel, assets: [asset, ...others] } }
  })
}

function durationOf(output: { metadata?: unknown }, fallback: number): number {
  const meta = output.metadata as { metadata?: { durationMs?: number } } | undefined
  const ms = meta?.metadata?.durationMs
  return typeof ms === 'number' && ms > 0 ? ms / 1000 : fallback
}

/** Check every scene with a pending generation once; attach finished ones and record failures. */
export async function collectFinishedScenes(projects: StoryboardProjects): Promise<void> {
  for (const projectId of readProjectIds()) {
    const project = readProject(projectId)
    if (!project) continue
    for (const scene of project.scenes) {
      const generationId = scene.pendingGenerationId
      if (!generationId) continue
      const fetched = await ApiClient.getGeneration(generationId)
      if (!fetched.ok) {
        if (fetched.error.code === 'GENERATION_NOT_FOUND') {
          const latest = readProject(projectId) ?? project
          projects.setProject(projectId, markGenerationFailed(latest, scene.id, generationId, 'The generation was removed from the queue.'))
        }
        continue
      }
      const generation = fetched.data
      if (generation.status === 'failed' || generation.status === 'cancelled') {
        const text = generation.status === 'cancelled'
          ? 'The generation was cancelled.'
          : FAILURE_TEXT[generation.error_code ?? ''] ?? `The generation failed (${generation.error_code ?? 'unknown error'}).`
        const latest = readProject(projectId) ?? project
        projects.setProject(projectId, markGenerationFailed(latest, scene.id, generationId, text))
        continue
      }
      if (generation.status !== 'succeeded') continue
      const output = generation.outputs.find((candidate) => candidate.media_kind === 'video')
      if (!output) {
        const latest = readProject(projectId) ?? project
        projects.setProject(projectId, markGenerationFailed(latest, scene.id, generationId, 'The generation produced no video.'))
        continue
      }
      const copied = await addVisualAssetToProject(output.path, projectId, 'video')
      const take: AssetTake = copied
        ? { ...copied, createdAt: Date.now() }
        : { path: output.path, createdAt: Date.now() }
      const latest = readProject(projectId) ?? project
      const next = attachVersion(latest, scene.id, generationId, take, durationOf(output, scene.duration))
      if (next === latest) continue
      projects.setProject(projectId, next)
      syncOpenEditor(next, findScene(next, scene.id).assetId)
    }
  }
}
