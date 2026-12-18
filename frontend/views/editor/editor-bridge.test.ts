/**
 * OSM: the MCP editor bridge's edits, run on the real editor functions and the real editor store.
 *
 * The editor's own modules import each other without file extensions (Vite resolves them), so this
 * file registers a resolve hook that adds ``.ts`` before loading them.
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

const ops = await import('./editor-bridge-ops.ts')
const commands = await import('./editor-bridge-commands.ts')
const registry = await import('./editor-bridge-registry.ts')
const storeCore = await import('./editor-store-core.ts')
const editorState = await import('./editor-state.ts')
const bridging = await import('./editor-project-bridging.ts')
const storage = await import('../../lib/project-storage.ts')
const model = await import('../../types/project-model.ts')

type EditorState = import('./editor-state.ts').EditorState
type Project = import('../../types/project-model.ts').Project
type Asset = import('../../types/project-model.ts').Asset
type TimelineClip = import('../../types/project-model.ts').TimelineClip

const V1 = 0
const V2 = 1
const A1 = 3

function asset(id: string, type: Asset['type'], duration?: number): Asset {
  return { id, type, path: `C:/media/${id}`, prompt: id, resolution: '540p', duration, createdAt: 1 }
}

function makeProject(id = 'project-1'): Project {
  const timeline = model.createDefaultTimeline('Timeline 1')
  return model.normalizeProject({
    id,
    name: 'Bridge',
    createdAt: 1,
    updatedAt: 1,
    assets: [asset('shot-a', 'video', 5), asset('shot-b', 'video', 5), asset('music', 'audio', 8)],
    timelines: [timeline],
    activeTimelineId: timeline.id,
  })
}

function stateOf(project: Project = makeProject()): EditorState {
  return editorState.createInitialEditorState(bridging.getEditorModel(project))
}

function clips(state: EditorState): TimelineClip[] {
  const timeline = state.editorModel.timelines.find((t) => t.id === state.editorModel.activeTimelineId)
  assert.ok(timeline)
  return timeline.clips
}

function clip(state: EditorState, id: string): TimelineClip {
  const found = clips(state).find((c) => c.id === id)
  assert.ok(found, `clip ${id} is missing`)
  return found
}

function place(state: EditorState, args: Record<string, unknown>) {
  return ops.placeClip(state, ops.readArgs(args))
}

/** Place a video; returns the state and its [video, audio] clip ids. */
function placeVideo(state: EditorState, assetId: string, extra: Record<string, unknown> = {}): [EditorState, string, string] {
  const placed = place(state, { asset_id: assetId, ...extra })
  const ids = placed.result.clip_ids as string[]
  const video = ids.find((id) => clip(placed.state, id).type === 'video')
  const audio = ids.find((id) => clip(placed.state, id).type === 'audio')
  assert.ok(video && audio)
  return [placed.state, video, audio]
}

const near = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 1e-6, `${actual} != ${expected}`)

describe('place_clip', () => {
  it('appends after the last clip, links the audio, places on an unpatched track, refuses audio on a video track', () => {
    // Bug: clips land on top of each other, a video loses its sound, or a clip lands on the wrong kind of track.
    let state = stateOf()
    let first: string
    let firstAudio: string
    ;[state, first, firstAudio] = placeVideo(state, 'shot-a')
    const [afterSecond, second] = placeVideo(state, 'shot-b')
    state = afterSecond

    assert.equal(clip(state, first).trackIndex, V1)
    assert.equal(clip(state, firstAudio).trackIndex, A1)
    assert.deepEqual(clip(state, first).linkedClipIds, [firstAudio])
    near(clip(state, second).startTime, 5)

    const tracksBefore = state.editorModel.timelines[0].tracks
    assert.equal(tracksBefore[V2].sourcePatched, false)
    const [onV2, v2Clip] = placeVideo(state, 'shot-a', { track_index: V2, start_time: 2 })
    assert.equal(clip(onV2, v2Clip).trackIndex, V2)
    near(clip(onV2, v2Clip).startTime, 2)
    assert.equal(onV2.editorModel.timelines[0].tracks[V2].sourcePatched, false)

    assert.throws(() => place(state, { asset_id: 'music', track_index: V1 }), /audio track/)
  })
})

describe('trim_clip', () => {
  it('keeps the picture and its audio on the same source range and refuses running past the media', () => {
    // Bug: the audio drifts from the picture, or a clip shows frames the file does not have.
    const [placed, video, audio] = placeVideo(stateOf(), 'shot-a')
    const trimmed = ops.trimClip(placed, ops.readArgs({ clip_id: video, source_in: 1, duration: 2 })).state

    for (const id of [video, audio]) {
      near(clip(trimmed, id).trimStart, 1)
      near(clip(trimmed, id).duration, 2)
      near(clip(trimmed, id).trimEnd, 2)
      near(clip(trimmed, id).startTime, 0)
    }
    assert.throws(
      () => ops.trimClip(placed, ops.readArgs({ clip_id: video, source_in: 1, duration: 4.5 })),
      /at most 4 s/,
    )
  })
})

describe('split_clip', () => {
  it('continues the source exactly at the cut and refuses a cut at the edge', () => {
    // Bug: a jump or a repeated piece of the source at the cut.
    const [placed, video, audio] = placeVideo(stateOf(), 'shot-a')
    const trimmed = ops.trimClip(placed, ops.readArgs({ clip_id: video, source_in: 1, duration: 4 })).state
    const split = ops.splitClip(trimmed, ops.readArgs({ clip_id: video, time: 2.5 }))
    const newIds = split.result.new_clip_ids as string[]
    assert.equal(newIds.length, 2)

    for (const firstId of [video, audio]) {
      const firstHalf = clip(split.state, firstId)
      const secondHalf = clips(split.state).find((c) => newIds.includes(c.id) && c.type === firstHalf.type)
      assert.ok(secondHalf)
      near(firstHalf.duration, 2.5)
      near(secondHalf.startTime, firstHalf.startTime + firstHalf.duration)
      near(secondHalf.trimStart, firstHalf.trimStart + firstHalf.duration)
      near(secondHalf.duration, 1.5)
    }
    assert.throws(() => ops.splitClip(trimmed, ops.readArgs({ clip_id: video, time: 0.05 })), /must fall inside/)
  })
})

describe('move_clip', () => {
  it('moves the linked audio in time, cuts the clip it lands on, refuses a locked or wrong-kind track', () => {
    // Bug: audio left behind, overlapping clips, or a clip moved onto a track the user locked.
    let state = stateOf()
    let a: string
    let aAudio: string
    ;[state, a, aAudio] = placeVideo(state, 'shot-a')
    ;[state] = placeVideo(state, 'shot-b')

    const moved = ops.moveClip(state, ops.readArgs({ clip_id: a, start_time: 3 })).state
    near(clip(moved, a).startTime, 3)
    near(clip(moved, aAudio).startTime, 3)
    for (const track of [V1, A1]) {
      const onTrack = clips(moved).filter((c) => c.trackIndex === track).sort((x, y) => x.startTime - y.startTime)
      for (let i = 1; i < onTrack.length; i += 1) {
        assert.ok(onTrack[i].startTime >= onTrack[i - 1].startTime + onTrack[i - 1].duration - 1e-6, 'clips overlap')
      }
    }

    assert.throws(() => ops.moveClip(state, ops.readArgs({ clip_id: a, track_index: A1 })), /cannot go on track/)
    const locked: EditorState = {
      ...state,
      editorModel: {
        ...state.editorModel,
        timelines: state.editorModel.timelines.map((t) => ({
          ...t,
          tracks: t.tracks.map((track, index) => (index === V2 ? { ...track, locked: true } : track)),
        })),
      },
    }
    assert.throws(() => ops.moveClip(locked, ops.readArgs({ clip_id: a, track_index: V2 })), /locked/)
  })
})

describe('delete_clips', () => {
  it('removes the linked audio unless keep_linked is set', () => {
    // Bug: deleting a shot leaves its sound playing on the timeline.
    const [placed, video, audio] = placeVideo(stateOf(), 'shot-a')

    const both = ops.deleteTimelineClips(placed, ops.readArgs({ clip_ids: [video] }), false).state
    assert.deepEqual(clips(both), [])

    const kept = ops.deleteTimelineClips(placed, ops.readArgs({ clip_ids: [video] }), true).state
    assert.deepEqual(clips(kept).map((c) => c.id), [audio])
    assert.equal(clip(kept, audio).linkedClipIds, undefined)
  })
})

describe('runEditorCommand', () => {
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

  it('saves edits to a closed project, applies them to an open one as one Undo step, refuses undo when closed', async () => {
    // Bug: the open editor's auto-save overwrites an agent edit made to storage, or the edit cannot be undone.
    const project = makeProject()
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    const projects = {
      setProject: (id: string, next: Project) => { storage.writeProject(id, next) },
      createProject: () => { throw new Error('not used') },
    }
    const saved = () => {
      const stored = storage.readProject(project.id)
      assert.ok(stored)
      return stored.timelines[0].clips
    }

    const closed = await commands.runEditorCommand(projects, 'place_clip', { project_id: project.id, asset_id: 'shot-a' })
    assert.equal(closed.applied_to, 'saved project')
    assert.equal(saved().length, 2)
    await assert.rejects(commands.runEditorCommand(projects, 'undo', { project_id: project.id }), /open in the editor/)

    const store = storeCore.createEditorStore(stateOf(storage.readProject(project.id) ?? project))
    const unregister = registry.registerOpenEditor(project.id, store)
    try {
      const open = await commands.runEditorCommand(projects, 'place_clip', { project_id: project.id, asset_id: 'shot-b' })
      assert.equal(open.applied_to, 'open editor')
      assert.equal(clips(store.getState().state).length, 4)
      assert.equal(store.getState().state.history.undoStack.length, 1)
      // The editor saves its own state; the bridge must not write behind its back.
      assert.equal(saved().length, 2)

      await commands.runEditorCommand(projects, 'undo', { project_id: project.id })
      assert.equal(clips(store.getState().state).length, 2)
    } finally {
      unregister()
    }
  })
})

describe('storyboard scene commands', () => {
  const storyboard = () => import('../storyboard/storyboard-model.ts')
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

  /** A saved project with one scene; ``sceneAsset`` is its current video, if any. */
  async function savedSceneProject(sceneAsset: string | null = null): Promise<{ projectId: string; sceneId: string }> {
    const { addScene, createScene } = await storyboard()
    const scene = { ...createScene({ title: '24B' }), assetId: sceneAsset }
    const project = addScene(
      { ...makeProject(), assets: [...makeProject().assets, asset('frame', 'image')] },
      scene,
    )
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    return { projectId: project.id, sceneId: scene.id }
  }

  async function versionPaths(projectId: string, sceneId: string): Promise<{ paths: string[]; current: string | null }> {
    const { sceneVersions, currentVersion } = await storyboard()
    const project = storage.readProject(projectId)
    assert.ok(project)
    const scene = project.scenes.find((candidate) => candidate.id === sceneId)
    assert.ok(scene)
    return {
      paths: sceneVersions(project, scene).map((version) => version.take.path),
      current: currentVersion(project, scene)?.path ?? null,
    }
  }

  it('update_scene asset_id attaches a project video to a scene that has none', async () => {
    // Bug: a clip made outside the storyboard cannot become the scene's version without regenerating.
    const { projectId, sceneId } = await savedSceneProject()
    await commands.runEditorCommand(projects, 'update_scene', { project_id: projectId, scene_id: sceneId, asset_id: 'shot-a' })
    assert.deepEqual(await versionPaths(projectId, sceneId), { paths: ['C:/media/shot-a'], current: 'C:/media/shot-a' })
  })

  it('update_scene asset_id refuses an image or an unknown asset and changes nothing', async () => {
    // Bug: a scene points at a picture or a missing asset and shows no playable version.
    const { projectId, sceneId } = await savedSceneProject()
    const before = storage.readProject(projectId)
    for (const assetId of ['frame', 'no-such-asset']) {
      await assert.rejects(
        commands.runEditorCommand(projects, 'update_scene', { project_id: projectId, scene_id: sceneId, asset_id: assetId }),
        /existing video asset/,
      )
    }
    assert.deepEqual(storage.readProject(projectId), before)
  })

  it('update_scene asset_id on a scene with another video refuses unless appending, then adds one newest version', async () => {
    // Bug: attaching a new take silently replaces the scene's earlier versions, or adds the same take twice.
    const { projectId, sceneId } = await savedSceneProject('shot-a')
    const attach = (extra: Record<string, unknown> = {}) =>
      commands.runEditorCommand(projects, 'update_scene', { project_id: projectId, scene_id: sceneId, asset_id: 'shot-b', ...extra })

    await assert.rejects(attach(), /already has another video asset/)
    assert.deepEqual(await versionPaths(projectId, sceneId), { paths: ['C:/media/shot-a'], current: 'C:/media/shot-a' })

    await attach({ append_asset_version: true })
    const appended = { paths: ['C:/media/shot-a', 'C:/media/shot-b'], current: 'C:/media/shot-b' }
    assert.deepEqual(await versionPaths(projectId, sceneId), appended)

    await attach({ append_asset_version: true })
    assert.deepEqual(await versionPaths(projectId, sceneId), appended)
  })

  it('delete_scene removes only that scene and keeps its video in the assets', async () => {
    // Bug (12): deleting a scene takes its neighbours or its video asset with it.
    const { addScene, createScene } = await storyboard()
    const { projectId, sceneId } = await savedSceneProject('shot-a')
    const other = createScene({ title: '25A' })
    storage.writeProject(projectId, addScene(storage.readProject(projectId)!, other))
    await commands.runEditorCommand(projects, 'delete_scene', { project_id: projectId, scene_id: sceneId })
    const project = storage.readProject(projectId)!
    assert.deepEqual(project.scenes.map((scene) => scene.id), [other.id])
    assert.ok(project.assets.some((candidate) => candidate.id === 'shot-a'))
  })

  it('restore_storyboard brings back scenes, ingredients and old versions but keeps assets added since', async () => {
    // Bug (13): undo leaves the appended version in place, or throws away media imported after the snapshot.
    const { addScene, createScene } = await storyboard()
    const { projectId, sceneId } = await savedSceneProject('shot-a')
    const before = storage.readProject(projectId)!
    const { snapshot } = await commands.runEditorCommand(projects, 'storyboard_snapshot', { project_id: projectId })
    await commands.runEditorCommand(projects, 'update_scene', { project_id: projectId, scene_id: sceneId, asset_id: 'shot-b', append_asset_version: true })
    await commands.runEditorCommand(projects, 'add_ingredient', { project_id: projectId, type: 'prop', name: 'Lamp' })
    const changed = storage.readProject(projectId)!
    storage.writeProject(projectId, addScene({ ...changed, assets: [...changed.assets, asset('imported-later', 'video', 3)] }, createScene({ title: 'Extra' })))

    await commands.runEditorCommand(projects, 'restore_storyboard', { project_id: projectId, snapshot })
    const restored = storage.readProject(projectId)!
    assert.deepEqual(restored.scenes, before.scenes)
    assert.deepEqual(restored.ingredients, before.ingredients)
    assert.deepEqual(await versionPaths(projectId, sceneId), { paths: ['C:/media/shot-a'], current: 'C:/media/shot-a' })
    assert.ok(restored.assets.some((candidate) => candidate.id === 'imported-later'))
  })

  it('restore_storyboard refuses a malformed snapshot and changes nothing', async () => {
    // Bug (14): a broken snapshot wipes the storyboard.
    const { projectId } = await savedSceneProject('shot-a')
    const before = storage.readProject(projectId)
    for (const snapshot of [undefined, { scenes: 'nope' }, { scenes: [], ingredients: [] }]) {
      await assert.rejects(
        commands.runEditorCommand(projects, 'restore_storyboard', { project_id: projectId, snapshot } as never),
        /storyboard_snapshot result/,
      )
    }
    assert.deepEqual(storage.readProject(projectId), before)
  })

  it('generate_scene refuses a start_frame_path that is not an image', async () => {
    // Bug: a video or text path reaches image-to-video and the job fails later in the queue.
    const { projectId, sceneId } = await savedSceneProject()
    await assert.rejects(
      commands.runEditorCommand(projects, 'generate_scene', { project_id: projectId, scene_id: sceneId, start_frame_path: 'C:/media/shot-a.mp4' }),
      /must name an image file/,
    )
    const project = storage.readProject(projectId)
    assert.equal(project?.scenes[0].pendingGenerationId, null)
  })
})

describe('set_storyboard_settings', () => {
  let written: Project[] = []
  const projects = {
    setProject: (id: string, next: Project) => { written.push(next); storage.writeProject(id, next) },
    createProject: () => { throw new Error('not used') },
  }
  const choice = { name: 'wan2.2_ti2v_5B.safetensors', family: 'wan22-ti2v', source: 'diffusion_models', label: 'Wan 2.2 5B', fast: true }

  beforeEach(() => {
    written = []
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

  function saved(settings: Partial<Project['storyboard']> = {}): string {
    const base = makeProject()
    const project = { ...base, storyboard: { ...base.storyboard, resolution: '720p', fps: 25, fadeOut: true, videoModel: choice, ...settings } }
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    return project.id
  }

  const stored = (id: string) => {
    const project = storage.readProject(id)
    assert.ok(project)
    return project.storyboard
  }

  it('changes only the aspect ratio when only the aspect ratio is given', async () => {
    // Bug: setting one field resets resolution, fps, fade-out and the video model to their defaults.
    const id = saved()
    await commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, aspect_ratio: '9:16' })
    assert.deepEqual(stored(id), { aspectRatio: '9:16', resolution: '720p', fps: 25, fadeOut: true, videoModel: choice })
  })

  it('saves resolution, fps and fade-out each on its own', async () => {
    // Bug: a field is ignored, or saved under the wrong name, when it is the only one given.
    const id = saved()
    await commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, resolution: '1080p' })
    assert.equal(stored(id).resolution, '1080p')
    await commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, fps: 48 })
    assert.equal(stored(id).fps, 48)
    await commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, fade_out: false })
    assert.equal(stored(id).fadeOut, false)
  })

  it('refuses a value the storyboard cannot render and saves nothing', async () => {
    // Bug: an unknown value is saved, and generation then quietly renders 16:9 / 540p.
    const id = saved({ aspectRatio: '16:9' })
    const cases: [Record<string, unknown>, RegExp][] = [
      [{ aspect_ratio: '9:20' }, /aspect_ratio must be one of 16:9, 21:9, 4:3, 1:1, 9:16/],
      [{ resolution: '4k' }, /resolution must be one of 360p, 540p, 720p, 1080p/],
      [{ fps: 30 }, /fps must be one of 24, 25, 48, 50/],
      [{ fade_out: 'yes' }, /fade_out must be true or false/],
      [{ aspect_ratio: '9:16', fps: 30 }, /fps must be one of/],
    ]
    for (const [args, message] of cases) {
      await assert.rejects(commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, ...args }), message)
    }
    assert.equal(written.length, 0)
    assert.equal(stored(id).aspectRatio, '16:9')
  })

  it('refuses a call that sets nothing', async () => {
    // Bug: a call with no fields reports success while changing nothing.
    const id = saved()
    await assert.rejects(
      commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id }),
      /Give at least one of aspect_ratio, resolution, fps, fade_out/,
    )
    assert.equal(written.length, 0)
  })

  it('reaches the live project while it is open, and survives the editor saving the timeline after it', async () => {
    // Bug: the open storyboard keeps the old value, or the editor's next save writes the old settings back.
    const id = saved()
    const open = storage.readProject(id)
    assert.ok(open)
    const store = storeCore.createEditorStore(stateOf(open))
    const unregister = registry.registerOpenEditor(id, store)
    try {
      await commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, aspect_ratio: '9:16' })
      assert.equal(written.at(-1)?.storyboard.aspectRatio, '9:16')
      const latest = storage.readProject(id)
      assert.ok(latest)
      const afterEditorSave = bridging.updatedProject(latest, store.getState().state.editorModel)
      assert.equal(afterEditorSave.storyboard.aspectRatio, '9:16')
    } finally {
      unregister()
    }
  })

  it('returns the settings as they are after the change', async () => {
    // Bug: the result does not show the saved settings, so the agent cannot confirm the change.
    const id = saved()
    const result = await commands.runEditorCommand(projects, 'set_storyboard_settings', { project_id: id, aspect_ratio: '9:16', resolution: '540p' })
    assert.deepEqual(result.storyboard, { aspectRatio: '9:16', resolution: '540p', fps: 25, fadeOut: true, videoModel: choice })
  })
})
