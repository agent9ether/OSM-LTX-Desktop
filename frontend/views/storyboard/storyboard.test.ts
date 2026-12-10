/**
 * OSM: the Storyboard's project logic (scenes, versions, the Storyboard cut) and its MCP commands, run
 * on the real editor functions and store.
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
const model = await import('../../types/project-model.ts')
const storage = await import('../../lib/project-storage.ts')
const commands = await import('../editor/editor-bridge-commands.ts')
const registry = await import('../editor/editor-bridge-registry.ts')
const storeCore = await import('../editor/editor-store-core.ts')
const editorState = await import('../editor/editor-state.ts')
const bridging = await import('../editor/editor-project-bridging.ts')

type Project = import('../../types/project-model.ts').Project
type AssetTake = import('../../types/project-model.ts').AssetTake

function makeProject(id = 'project-1'): Project {
  const timeline = model.createDefaultTimeline('My edit')
  return model.normalizeProject({
    id,
    name: 'Film',
    createdAt: 1,
    updatedAt: 1,
    assets: [],
    timelines: [timeline],
    activeTimelineId: timeline.id,
  })
}

function take(name: string, createdAt = 1): AssetTake {
  return { path: `C:/out/${name}.mp4`, smallThumbnailPath: `C:/out/${name}.jpg`, createdAt }
}

/** A project with scenes titled ``titles`` (in order); returns it and their ids. */
function withScenes(titles: string[]): [Project, string[]] {
  let project = makeProject()
  const ids: string[] = []
  for (const title of titles) {
    const scene = sb.createScene({ title, prompt: `${title} prompt` })
    project = sb.addScene(project, scene)
    ids.push(scene.id)
  }
  return [project, ids]
}

/** Run a generation for a scene to completion with ``clip`` as its output. */
function generated(project: Project, sceneId: string, generationId: string, clip: AssetTake): Project {
  return sb.attachVersion(sb.markGenerationStarted(project, sceneId, generationId), sceneId, generationId, clip, 5)
}

const titles = (project: Project) => project.scenes.map((scene) => scene.title)

describe('scene versions', () => {
  it('attaches finished clips as current versions, ignores stale jobs and records failures', () => {
    // Bug: the wrong clip lands on a scene, versions are lost, or a failed job leaves it "generating".
    let [project, [scene]] = withScenes(['Arrival'])
    project = generated(project, scene, 'gen-1', take('first'))
    const asset = sb.sceneAsset(project, sb.findScene(project, scene))
    assert.ok(asset)
    assert.equal(asset.type, 'video')
    assert.equal(sb.findScene(project, scene).pendingGenerationId, null)

    project = generated(project, scene, 'gen-2', take('second', 2))
    assert.deepEqual(sb.sceneVersions(project, sb.findScene(project, scene)).map((v) => [v.take.path, v.current]), [
      ['C:/out/first.mp4', false],
      ['C:/out/second.mp4', true],
    ])
    assert.equal(project.assets.length, 1)

    // A job the scene no longer waits for (cancelled, then regenerated) must not attach.
    project = sb.markGenerationStarted(project, scene, 'gen-4')
    const stale = sb.attachVersion(project, scene, 'gen-3', take('stale'), 5)
    assert.equal(stale, project)

    const failed = sb.markGenerationFailed(project, scene, 'gen-4', 'The GPU ran out of memory.')
    assert.equal(sb.findScene(failed, scene).pendingGenerationId, null)
    assert.equal(sb.findScene(failed, scene).lastError, 'The GPU ran out of memory.')
    assert.equal(sb.sceneVersions(failed, sb.findScene(failed, scene)).length, 2)
  })

  it('uses the chosen version for playback and the cut, and refuses a missing one', () => {
    // Bug: the cut uses a different take than the one the user picked.
    let [project, [scene]] = withScenes(['Arrival'])
    project = generated(project, scene, 'gen-1', take('first'))
    project = generated(project, scene, 'gen-2', take('second', 2))

    project = sb.setCurrentVersion(project, scene, 0)
    assert.equal(sb.currentVersion(project, sb.findScene(project, scene))?.path, 'C:/out/first.mp4')
    const asset = sb.sceneAsset(project, sb.findScene(project, scene))
    assert.equal(asset?.path, 'C:/out/first.mp4')
    const cut = sb.buildStoryboardTimeline(project).project
    assert.equal(cut.timelines.at(-1)?.clips.find((clip) => clip.type === 'video')?.asset?.path, 'C:/out/first.mp4')

    assert.throws(() => sb.setCurrentVersion(project, scene, 5), /no version 6/)
  })
})

describe('storyboard cut', () => {
  it('builds a new timeline in scene order, skips scenes without a version, leaves other timelines alone', () => {
    // Bug: the user's own timeline is overwritten, or scenes come out of order.
    let [project, [a, b, c]] = withScenes(['A', 'B', 'C'])
    project = generated(project, c, 'gen-c', take('c'))
    project = generated(project, a, 'gen-a', take('a'))
    const mine = project.timelines[0]

    const first = sb.buildStoryboardTimeline(project)
    const cut = first.project.timelines.find((timeline) => timeline.id === first.timelineId)
    assert.ok(cut)
    assert.equal(cut.name, 'Storyboard cut')
    const videos = cut.clips.filter((clip) => clip.type === 'video').sort((x, y) => x.startTime - y.startTime)
    assert.deepEqual(videos.map((clip) => clip.asset?.path), ['C:/out/a.mp4', 'C:/out/c.mp4'])
    assert.equal(videos[1].startTime, videos[0].startTime + videos[0].duration)
    assert.deepEqual(first.skipped, ['B'])
    assert.deepEqual(first.project.timelines[0], mine)
    assert.ok(b)

    const second = sb.buildStoryboardTimeline(first.project)
    assert.equal(second.project.timelines.at(-1)?.name, 'Storyboard cut 2')
    assert.throws(() => sb.buildStoryboardTimeline(withScenes(['Empty'])[0]), /No scene has a generated version/)
  })
})

describe('scene edits', () => {
  it('keeps order on move, duplicate and delete, keeps media on delete, snaps lengths', () => {
    // Bug: the storyboard gets jumbled, or deleting a scene deletes its videos.
    let [project, [a, b, c]] = withScenes(['A', 'B', 'C'])
    project = sb.moveScene(project, c, 0)
    assert.deepEqual(titles(project), ['C', 'A', 'B'])
    project = sb.duplicateScene(project, a)
    assert.deepEqual(titles(project), ['C', 'A', 'A (copy)', 'B'])
    assert.equal(project.scenes[2].assetId, null)

    project = generated(project, b, 'gen-b', take('b'))
    project = sb.deleteScene(project, b)
    assert.deepEqual(titles(project), ['C', 'A', 'A (copy)'])
    assert.equal(project.assets.length, 1)

    project = sb.updateScene(project, a, { duration: 7 })
    assert.ok((model.sceneDurationValues as readonly number[]).includes(sb.findScene(project, a).duration))
    assert.equal(sb.createScene({ duration: 11 }).duration, 10)
  })

  it('sends the dialog with the prompt and refuses a scene with no prompt', () => {
    // Bug: a generation runs without its dialog, or from an empty prompt.
    const scene = sb.createScene({ title: 'Lamp', prompt: 'An old keeper by a lamp.', dialog: 'Jonas: "You\'re late."' })
    const prompt = sb.scenePrompt(scene)
    assert.ok(prompt.startsWith('An old keeper by a lamp.'))
    assert.ok(prompt.includes('Jonas: "You\'re late."'))
    assert.equal(sb.scenePrompt(sb.createScene({ prompt: 'Waves.' })), 'Waves.')
    assert.throws(() => sb.scenePrompt(sb.createScene({ title: 'Blank', prompt: '   ' })), /has no prompt/)
  })
})

describe('storyboard MCP commands', () => {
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

  it('adds, edits and moves scenes, rejects bad values, and cuts into an open editor as one Undo step', async () => {
    // Bug: the editor's auto-save wipes out a cut the agent made while the project was open.
    const project = makeProject()
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    const projects = {
      setProject: (id: string, next: Project) => { storage.writeProject(id, next) },
      createProject: () => { throw new Error('not used') },
    }
    const run = (op: string, args: Record<string, unknown>) => commands.runEditorCommand(projects, op, { project_id: project.id, ...args })
    const saved = () => {
      const stored = storage.readProject(project.id)
      assert.ok(stored)
      return stored
    }

    const first = await run('add_scene', { title: 'Arrival', prompt: 'Cliff path at sunset.', act: 'Act I', status: 'approved' })
    const second = await run('add_scene', { title: 'Storm', prompt: 'Waves at night.' })
    await run('move_scene', { scene_id: second.scene_id, position: 1 })
    await run('update_scene', { scene_id: first.scene_id, dialog: 'Eva: "Here."' })
    assert.deepEqual(titles(saved()), ['Storm', 'Arrival'])
    const arrival = sb.findScene(saved(), first.scene_id as string)
    assert.equal(arrival.status, 'approved')
    assert.equal(arrival.dialog, 'Eva: "Here."')
    await assert.rejects(run('update_scene', { scene_id: first.scene_id, status: 'done' }), /'status' must be one of/)

    storage.writeProject(project.id, generated(saved(), first.scene_id as string, 'gen-1', take('arrival')))
    const store = storeCore.createEditorStore(editorState.createInitialEditorState(bridging.getEditorModel(saved())))
    const unregister = registry.registerOpenEditor(project.id, store)
    try {
      const cut = await run('storyboard_to_timeline', {})
      assert.equal(cut.applied_to, 'open editor')
      const timelines = store.getState().state.editorModel.timelines
      assert.ok(timelines.some((timeline) => timeline.id === cut.timeline_id))
      assert.equal(store.getState().state.history.undoStack.length, 1)
    } finally {
      unregister()
    }
  })
})

describe('older projects', () => {
  it('opens a project saved before storyboards with no scenes and default settings', () => {
    // Bug: existing projects fail to load after the upgrade.
    const old = {
      version: 2,
      id: 'old',
      name: 'Before storyboards',
      createdAt: 1,
      updatedAt: 1,
      bins: {},
      assets: [],
      timelines: [model.createDefaultTimeline()],
    }
    const project = model.normalizeProject(old)
    assert.deepEqual(project.scenes, [])
    assert.equal(project.storyboard.resolution, '540p')
    assert.equal(project.storyboard.aspectRatio, '16:9')
  })
})
