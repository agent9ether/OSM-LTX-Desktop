/**
 * OSM: episodes of a series project, as pure functions on a project (no React, no IPC), shared by the
 * Storyboard, the editor bridge and the assistant.
 *
 * ``project.episodes`` holds them in order; a scene belongs to one through ``scene.episodeId`` (null:
 * none). Scenes stay in the one storyboard list, so an episode's scenes are the scenes pointing at it,
 * in storyboard order. Deleting an episode never deletes a scene.
 */
import type { Episode, Project, Scene } from '../../types/project-model'
import { StoryboardError } from './storyboard-model'

/** Which scenes the Storyboard shows: every scene, one episode's, or the ones in no episode. */
export type EpisodeFilter = 'all' | 'none' | string

function makeId(): string {
  return `episode-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`
}

function changed(project: Project, fields: Partial<Project>): Project {
  return { ...project, ...fields, updatedAt: Date.now() }
}

export function findEpisode(project: Project, episodeId: string): Episode {
  const episode = project.episodes.find((candidate) => candidate.id === episodeId)
  if (!episode) throw new StoryboardError(`No episode '${episodeId}' in this project.`)
  return episode
}

/** A new episode at the end, titled ``title`` or "Episode N". */
export function addEpisode(project: Project, title?: string): { project: Project; episodeId: string } {
  const episode: Episode = { id: makeId(), title: title?.trim() || `Episode ${project.episodes.length + 1}` }
  return { project: changed(project, { episodes: [...project.episodes, episode] }), episodeId: episode.id }
}

export function renameEpisode(project: Project, episodeId: string, title: string): Project {
  findEpisode(project, episodeId)
  const name = title.trim()
  if (!name) throw new StoryboardError('An episode needs a title.')
  return changed(project, { episodes: project.episodes.map((episode) => episode.id === episodeId ? { ...episode, title: name } : episode) })
}

/** Move an episode to position ``toIndex`` (clamped). */
export function moveEpisode(project: Project, episodeId: string, toIndex: number): Project {
  const episode = findEpisode(project, episodeId)
  const rest = project.episodes.filter((candidate) => candidate.id !== episodeId)
  const at = Math.max(0, Math.min(rest.length, toIndex))
  return changed(project, { episodes: [...rest.slice(0, at), episode, ...rest.slice(at)] })
}

/** Remove an episode. Its scenes stay on the storyboard, in no episode. */
export function deleteEpisode(project: Project, episodeId: string): Project {
  findEpisode(project, episodeId)
  return changed(project, {
    episodes: project.episodes.filter((episode) => episode.id !== episodeId),
    scenes: project.scenes.map((scene) => scene.episodeId === episodeId ? { ...scene, episodeId: null } : scene),
  })
}

/** Put a scene in an episode (or, with null, in none). Only the episode changes. */
export function setSceneEpisode(project: Project, sceneId: string, episodeId: string | null): Project {
  if (!project.scenes.some((scene) => scene.id === sceneId)) throw new StoryboardError(`No scene '${sceneId}' in this project.`)
  if (episodeId !== null) findEpisode(project, episodeId)
  return changed(project, { scenes: project.scenes.map((scene) => scene.id === sceneId ? { ...scene, episodeId } : scene) })
}

/** The scenes a filter shows, in storyboard order, with their index in the whole storyboard. */
export function episodeScenes(project: Project, filter: EpisodeFilter): { scene: Scene; index: number }[] {
  return project.scenes.flatMap((scene, index) => {
    if (filter === 'all') return [{ scene, index }]
    if (filter === 'none') return scene.episodeId === null ? [{ scene, index }] : []
    return scene.episodeId === filter ? [{ scene, index }] : []
  })
}

/**
 * Add ``scene`` to an episode (or none): after ``afterSceneId`` when given, else after the episode's
 * last scene, else at the end. An unknown episode is refused before anything changes.
 */
export function addSceneToEpisode(project: Project, scene: Scene, episodeId: string | null, afterSceneId?: string | null): Project {
  if (episodeId !== null) findEpisode(project, episodeId)
  const placed: Scene = { ...scene, episodeId }
  let after = afterSceneId ?? null
  if (!after && episodeId !== null) after = episodeScenes(project, episodeId).at(-1)?.scene.id ?? null
  const scenes = [...project.scenes]
  const index = after ? scenes.findIndex((candidate) => candidate.id === after) : -1
  scenes.splice(index >= 0 ? index + 1 : scenes.length, 0, placed)
  return changed(project, { scenes })
}

/** "01", "02"… for a scene's place among the scenes shown. */
export function sceneNumber(position: number): string {
  return String(position + 1).padStart(2, '0')
}
