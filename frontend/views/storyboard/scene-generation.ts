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
  sceneStartImage,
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

/** Queue a scene's next version. Returns the generation id. */
export async function queueSceneGeneration(projects: StoryboardProjects, projectId: string, sceneId: string): Promise<string> {
  const project = readProject(projectId)
  if (!project) throw new StoryboardError(`No project '${projectId}'.`)
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId) throw new StoryboardError(`Scene '${scene.title}' is already generating.`)
  const settings = project.storyboard
  const startImage = sceneStartImage(project, scene)
  const params: Params = {
    prompt: scenePrompt(scene, project.ingredients),
    model: await activeVideoModel(),
    duration: snapDuration(scene.duration) as Params['duration'],
    resolution: RESOLUTIONS.includes(settings.resolution as Params['resolution']) ? settings.resolution as Params['resolution'] : '540p',
    aspectRatio: ASPECTS.includes(settings.aspectRatio as Params['aspectRatio']) ? settings.aspectRatio as Params['aspectRatio'] : '16:9',
    fps: FPS.includes(settings.fps as Params['fps']) ? settings.fps as Params['fps'] : 24,
    cameraMotion: 'none',
    negativePrompt: '',
    passShape: 'auto',
    promptProvenance: 'typed',
  }
  let created
  if (startImage) {
    // Image-to-video from the start-frame ingredient's main image. The frame keeps the storyboard's
    // aspect ratio; the image is cropped to it.
    const imported = await ApiClient.ingestAsset({ path: startImage.path })
    if (!imported.ok) throw new StoryboardError(`Could not use the start image: ${imported.error.message}`)
    created = await ApiClient.createImageToVideo({
      contract_version: 1,
      params,
      inputs: { startFrame: { assetId: imported.data.id } },
    })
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
