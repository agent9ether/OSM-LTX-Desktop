/**
 * OSM: Character Swap on a storyboard scene. The scene's current video goes to the user's
 * OpenJutsu app with a character ingredient's main image; the result becomes the scene's next
 * version (SceneGenerationWatcher attaches it like any scene generation).
 */
import { ApiClient } from '../../lib/api-client'
import { readProject } from '../../lib/project-storage'
import type { Project } from '../../types/project-model'
import { mainImage } from '../ingredients/ingredients-model'
import { swapRole, swappableCharacters } from './scene-swap-model'
import { StoryboardError, currentVersion, findScene, markGenerationStarted } from './storyboard-model'

export { swapRole, swappableCharacters }

type StoryboardProjects = { setProject: (projectId: string, project: Project) => void }

async function assetIdFor(path: string, what: string): Promise<string> {
  const imported = await ApiClient.ingestAsset({ path })
  if (!imported.ok) throw new StoryboardError(`Could not use the ${what}: ${imported.error.message}`)
  return imported.data.id
}

/** Queue a swap of the scene's current version for the character. Returns the generation id. */
export async function queueSceneCharacterSwap(
  projects: StoryboardProjects,
  projectId: string,
  sceneId: string,
  ingredientId: string,
): Promise<string> {
  const project = readProject(projectId)
  if (!project) throw new StoryboardError(`No project '${projectId}'.`)
  const scene = findScene(project, sceneId)
  if (scene.pendingGenerationId) throw new StoryboardError('This scene is already generating.')
  const take = currentVersion(project, scene)
  if (!take) throw new StoryboardError('This scene has no video to swap yet. Generate it first.')
  const ingredient = swappableCharacters(project, scene).find((candidate) => candidate.id === ingredientId)
  const image = ingredient ? mainImage(ingredient) : null
  if (!ingredient || !image) throw new StoryboardError('Pick a character ingredient of this scene that has a main image.')
  const created = await ApiClient.createCharacterSwap({
    contract_version: 1,
    inputs: {
      video: { assetId: await assetIdFor(take.path, "scene's video") },
      character: { assetId: await assetIdFor(image.path, `image of ${ingredient.name}`) },
    },
    params: { role: swapRole(ingredient), resolution: '736p', keepLipSync: true, startSeconds: 0, lengthSeconds: 0 },
  })
  if (!created.ok) throw new StoryboardError(created.error.message)
  const latest = readProject(projectId) ?? project
  projects.setProject(projectId, markGenerationStarted(latest, sceneId, created.data.id))
  return created.data.id
}
