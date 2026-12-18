/**
 * OSM: episodes on the storyboard (episodes-model.ts), the per-episode Storyboard cut, and the editor
 * bridge commands the assistant uses.
 *
 * The editor modules import each other without file extensions (Vite resolves them), so this file
 * registers a resolve hook that adds ``.ts`` before loading them.
 */
import assert from 'node:assert/strict'
import { register } from 'node:module'
import { beforeEach, describe, it } from 'node:test'

register(
  'data:text/javascript,' +
    encodeURIComponent(`
export async function resolve(specifier, context, next) {
  try {
    return await next(specifier, context)
  } catch (error) {
    const relative = specifier.startsWith('./') || specifier.startsWith('../')
    if (relative && !specifier.split('/').pop().includes('.')) return next(specifier + '.ts', context)
    throw error
  }
}`),
  import.meta.url,
)

const sb = await import('./storyboard-model.ts')
const ep = await import('./episodes-model.ts')
const model = await import('../../types/project-model.ts')
const storage = await import('../../lib/project-storage.ts')
const commands = await import('../editor/editor-bridge-commands.ts')

type Project = import('../../types/project-model.ts').Project

function makeProject(): Project {
  const timeline = model.createDefaultTimeline('My edit')
  return model.normalizeProject({
    id: 'project-1', name: 'Series', createdAt: 1, updatedAt: 1, assets: [], timelines: [timeline], activeTimelineId: timeline.id,
  })
}

/** Two episodes; scenes A1, B1, A2 (A = episode 1, B = episode 2) and one scene in none. */
function series(): { project: Project; e1: string; e2: string; ids: Record<string, string> } {
  let project = makeProject()
  const first = ep.addEpisode(project)
  const second = ep.addEpisode(first.project)
  project = second.project
  const ids: Record<string, string> = {}
  for (const [title, episodeId] of [['A1', first.episodeId], ['B1', second.episodeId], ['A2', first.episodeId], ['Loose', null]] as const) {
    const scene = sb.createScene({ title })
    project = sb.addScene(project, { ...scene, episodeId })
    ids[title] = scene.id
  }
  return { project, e1: first.episodeId, e2: second.episodeId, ids }
}

const titles = (project: Project, filter: string) => ep.episodeScenes(project, filter).map(({ scene }) => scene.title)

describe('episodes', () => {
  it('loads an old project without episodes unchanged, every scene shown', () => {
    // Bug (1): projects made before episodes lose scenes or fail to load.
    const old = model.normalizeProject({ ...makeProject(), scenes: [{ id: 's1', title: 'Old', createdAt: 1 }] } as never)
    assert.deepEqual(old.episodes, [])
    assert.equal(old.scenes[0].episodeId, null)
    assert.deepEqual(titles(old, 'all'), ['Old'])
  })

  it('appends a new episode named "Episode N"', () => {
    // Bug (2): a new episode lands first, or comes without a usable title.
    const { project } = series()
    const added = ep.addEpisode(project)
    assert.deepEqual(added.project.episodes.map((episode) => episode.title), ['Episode 1', 'Episode 2', 'Episode 3'])
    assert.equal(added.project.episodes.at(-1)!.id, added.episodeId)
  })

  it('shows only the picked episode’s scenes, in storyboard order', () => {
    // Bug (3): another episode's scenes leak in, or the order changes.
    const { project, e1, e2 } = series()
    assert.deepEqual(titles(project, e1), ['A1', 'A2'])
    assert.deepEqual(titles(project, e2), ['B1'])
    assert.deepEqual(titles(project, 'none'), ['Loose'])
  })

  it('adds a scene to the picked episode, after that episode’s last scene', () => {
    // Bug (4): a scene added in Episode 1 lands at the end of the storyboard, or in no episode.
    const { project, e1 } = series()
    const added = ep.addSceneToEpisode(project, sb.createScene({ title: 'A3' }), e1)
    assert.deepEqual(added.scenes.map((scene) => scene.title), ['A1', 'B1', 'A2', 'A3', 'Loose'])
    assert.deepEqual(titles(added, e1), ['A1', 'A2', 'A3'])
  })

  it('moving a scene to another episode keeps its versions, ingredients and start frame', () => {
    // Bug (5): a moved scene loses its generated video or its linked ingredients.
    const { project, e2, ids } = series()
    const withVideo = { ...project, scenes: project.scenes.map((scene) => scene.id === ids.A1
      ? { ...scene, assetId: 'video-1', ingredientIds: ['ing-1'], startFrameIngredientId: 'ing-1' } : scene) }
    const moved = ep.setSceneEpisode(withVideo, ids.A1, e2)
    const scene = sb.findScene(moved, ids.A1)
    assert.deepEqual([scene.episodeId, scene.assetId, scene.ingredientIds, scene.startFrameIngredientId], [e2, 'video-1', ['ing-1'], 'ing-1'])
  })

  it('deleting an episode keeps its scenes, in no episode', () => {
    // Bug (6): deleting Episode 1 deletes its scenes and their videos with it.
    const { project, e1 } = series()
    const removed = ep.deleteEpisode(project, e1)
    assert.equal(removed.scenes.length, 4)
    assert.deepEqual(titles(removed, 'none'), ['A1', 'A2', 'Loose'])
    assert.deepEqual(removed.episodes.map((episode) => episode.title), ['Episode 2'])
  })

  it('numbers scenes from 01 in each episode', () => {
    // Bug (7): Episode 2's first scene shows as Scene 02 because it counts the whole storyboard.
    const { project, e2 } = series()
    const shown = ep.episodeScenes(project, e2).map(({ scene }, position) => `${ep.sceneNumber(position)} ${scene.title}`)
    assert.deepEqual(shown, ['01 B1'])
  })
})

describe('episode cut and bridge', () => {
  const projects = {
    setProject: (id: string, next: Project) => { storage.writeProject(id, next) },
    createProject: () => { throw new Error('not used') },
  }

  beforeEach(() => {
    const store = new Map<string, string>()
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      value: {
        getItem: (key: string) => store.get(key) ?? null,
        setItem: (key: string, value: string) => { store.set(key, value) },
        removeItem: (key: string) => { store.delete(key) },
        clear: () => store.clear(),
      },
    })
    Object.defineProperty(globalThis, 'window', { configurable: true, value: {} })
  })

  function withVideos(): ReturnType<typeof series> {
    const built = series()
    const take = (name: string) => ({ path: `C:/out/${name}.mp4`, createdAt: 1 })
    let project = built.project
    for (const title of ['A1', 'B1', 'A2']) {
      project = sb.attachVersion(sb.markGenerationStarted(project, built.ids[title], `job-${title}`), built.ids[title], `job-${title}`, take(title), 5)
    }
    return { ...built, project }
  }

  it('Open in Timeline for an episode cuts only its scenes, named after it, and leaves other timelines alone', () => {
    // Bug (8): the episode cut includes the whole series, or overwrites an earlier cut.
    const { project, e1 } = withVideos()
    const built = sb.buildStoryboardTimeline(project, e1)
    const timeline = built.project.timelines.find((candidate) => candidate.id === built.timelineId)!
    assert.equal(timeline.name, `${sb.STORYBOARD_TIMELINE_NAME} — Episode 1`)
    const paths = timeline.clips.filter((clip) => clip.type === 'video').map((clip) => built.project.assets.find((asset) => asset.id === clip.assetId)?.path)
    assert.deepEqual(paths, ['C:/out/A1.mp4', 'C:/out/A2.mp4'])
    assert.deepEqual(built.project.timelines.slice(0, -1).map((candidate) => candidate.id), project.timelines.map((candidate) => candidate.id))
  })

  it('get_project lists the episodes and each scene’s episode', async () => {
    // Bug (9): the assistant cannot tell which episode a scene belongs to.
    const { project, e1, e2, ids } = series()
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    const read = await commands.runEditorCommand(projects, 'get_project', { project_id: project.id }) as {
      episodes: { id: string; title: string }[]; scenes: { id: string; episode_id: string | null }[]
    }
    assert.deepEqual(read.episodes, [{ id: e1, title: 'Episode 1' }, { id: e2, title: 'Episode 2' }])
    assert.equal(read.scenes.find((scene) => scene.id === ids.B1)!.episode_id, e2)
    assert.equal(read.scenes.find((scene) => scene.id === ids.Loose)!.episode_id, null)
  })

  it('add_scene with an unknown episode is refused and changes nothing', async () => {
    // Bug (10): a typo in the episode id adds a scene that belongs to no episode the user can see.
    const { project } = series()
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    await assert.rejects(
      commands.runEditorCommand(projects, 'add_scene', { project_id: project.id, title: 'X', episode_id: 'episode-nope' }),
      /No episode 'episode-nope'/,
    )
    assert.deepEqual(storage.readProject(project.id), project)
  })
})
