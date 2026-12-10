/**
 * OSM: the Review tab's project logic (comments, version verdicts, history, the cut's scene positions,
 * transitions into the timeline) and its MCP commands.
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
const review = await import('./review-model.ts')
const model = await import('../../types/project-model.ts')
const storage = await import('../../lib/project-storage.ts')
const commands = await import('../editor/editor-bridge-commands.ts')

type Project = import('../../types/project-model.ts').Project
type Scene = import('../../types/project-model.ts').Scene

function makeProject(titles: string[] = ['A']): Project {
  const timeline = model.createDefaultTimeline('My edit')
  let project = model.normalizeProject({
    id: 'project-1',
    name: 'Film',
    createdAt: 1,
    updatedAt: 1,
    assets: [],
    timelines: [timeline],
    activeTimelineId: timeline.id,
  })
  for (const title of titles) project = sb.addScene(project, sb.createScene({ title, prompt: `${title} shot.`, duration: 5 }))
  return project
}

/** Run one generation of ``sceneId`` to completion; its clip is ``name`` and lasts ``seconds``. */
function generated(project: Project, sceneId: string, name: string, seconds = 5): Project {
  const generationId = `gen-${name}`
  const started = sb.markGenerationStarted(project, sceneId, generationId)
  return sb.attachVersion(started, sceneId, generationId, { path: `C:/out/${name}.mp4`, createdAt: 1 }, seconds)
}

const scene = (project: Project, index = 0): Scene => project.scenes[index]

describe('comments', () => {
  it('refuses empty text and negative times, saves resolve and reopen, and logs each step', () => {
    // Bug: empty notes are posted, a resolve does not stick, or comments leave no trace in the history.
    let project = makeProject()
    const id = scene(project).id
    assert.throws(() => review.addComment(project, id, '   '), /needs some text/)
    assert.throws(() => review.addComment(project, id, 'Too dark', { at: -1 }), /zero or more seconds/)

    const added = review.addComment(project, id, '  Too dark here  ', { at: 1.2 })
    project = added.project
    const [comment] = scene(project).comments
    assert.deepEqual([comment.text, comment.author, comment.at, comment.resolved], ['Too dark here', 'You', 1.2, false])
    assert.equal(review.openComments(scene(project)), 1)

    project = review.setCommentResolved(project, id, added.commentId, true)
    assert.equal(review.openComments(scene(project)), 0)
    project = review.setCommentResolved(project, id, added.commentId, false)
    assert.equal(scene(project).comments[0].resolved, false)
    assert.deepEqual(scene(project).events.map((event) => event.text), ['You commented', 'Comment resolved', 'Comment reopened'])
    assert.throws(() => review.setCommentResolved(project, id, 'nope', true), /No comment 'nope'/)
  })
})

describe('version verdicts', () => {
  it('stay with their own video when versions are added or switched, keep the note, refuse unknown versions', () => {
    // Bug: an Approved mark jumps to a different version after a regenerate.
    let project = makeProject()
    const id = scene(project).id
    project = generated(project, id, 'one')
    project = generated(project, id, 'two')
    project = review.setVersionVerdict(project, id, 0, 'approved', 'The good one')
    project = review.setVersionVerdict(project, id, 1, 'rejected')

    project = generated(project, id, 'three')
    project = sb.setCurrentVersion(project, id, 0)
    const verdicts = sb.sceneVersions(project, scene(project)).map((version) => review.versionVerdict(scene(project), version.take.path))
    assert.deepEqual(verdicts, ['approved', 'rejected', 'draft'])

    project = review.setVersionVerdict(project, id, 0, 'in-review')
    assert.equal(review.versionNote(scene(project), 'C:/out/one.mp4'), 'The good one')
    assert.throws(() => review.setVersionVerdict(project, id, 7, 'approved'), /has no version 8/)
  })
})

describe('scene history', () => {
  it('logs generations, failures, status and text edits and version switches, newest kept up to the cap', () => {
    // Bug: the revision history misses what happened, or grows without limit.
    let project = makeProject()
    const id = scene(project).id
    project = generated(project, id, 'one')
    project = sb.markGenerationStarted(project, id, 'gen-x')
    project = sb.markGenerationFailed(project, id, 'gen-x', 'The GPU ran out of memory.')
    project = generated(project, id, 'two')
    project = sb.updateScene(project, id, { status: 'approved', prompt: 'New prompt.', dialog: 'Eva: "Hi."' })
    project = sb.setCurrentVersion(project, id, 0)
    assert.deepEqual(scene(project).events.map((event) => event.text), [
      'Generation queued',
      'Version 1 generated',
      'Generation queued',
      'Generation failed: The GPU ran out of memory.',
      'Generation queued',
      'Version 2 generated',
      'Status: Draft → Approved',
      'Prompt, Dialog edited',
      'Version 1 made current',
    ])

    for (let n = 0; n < review.MAX_SCENE_EVENTS + 20; n += 1) project = review.setSceneTransition(project, id, n % 2 ? 'cut' : 'dissolve')
    const events = scene(project).events
    assert.equal(events.length, review.MAX_SCENE_EVENTS)
    assert.equal(events.at(-1)?.text, 'Transition set to Cut')
  })
})

describe('scene positions in the cut', () => {
  it("follow each current version's real length and fall back to the planned length", () => {
    // Bug: the playhead and lanes drift out of line with the video being played.
    let project = makeProject(['A', 'B', 'C'])
    project = generated(project, scene(project, 0).id, 'a', 3.04)
    project = generated(project, scene(project, 2).id, 'c', 2.5)
    const ranges = review.sceneRanges(project).map((range) => [range.number, range.start, range.end])
    assert.deepEqual(ranges, [[1, 0, 3.04], [2, 3.04, 8.04], [3, 8.04, 10.54]])
    assert.equal(review.sceneAt(project, 3.5)?.scene.title, 'B')
    assert.equal(review.sceneAt(project, 99)?.scene.title, 'C')
  })
})

describe('transitions in the timeline', () => {
  it('join clips with dissolves and fades, fade the first scene in and the last out, leave cuts alone', () => {
    // Bug: transitions chosen in Review never reach the Timeline, or land on the wrong clips.
    let project = makeProject(['A', 'B', 'C', 'D'])
    project.scenes.forEach((candidate, index) => { project = generated(project, candidate.id, `clip${index}`) })
    const [a, b, c, d] = project.scenes.map((candidate) => candidate.id)
    project = review.setSceneTransition(project, a, 'fade-black')
    project = review.setSceneTransition(project, b, 'dissolve')
    project = review.setSceneTransition(project, c, 'cut')
    project = review.setSceneTransition(project, d, 'fade-white')
    project = { ...project, storyboard: { ...project.storyboard, fadeOut: true } }

    const built = sb.buildStoryboardTimeline(project)
    const cut = built.project.timelines.find((timeline) => timeline.id === built.timelineId)
    assert.ok(cut)
    const pictures = cut.clips.filter((clip) => clip.type === 'video').sort((x, y) => x.startTime - y.startTime)
    const edges = pictures.map((clip) => [clip.transitionIn.type, clip.transitionOut.type])
    assert.deepEqual(edges, [
      ['fade-to-black', 'dissolve'],
      ['dissolve', 'none'],
      ['none', 'fade-to-white'],
      ['fade-to-white', 'fade-to-black'],
    ])
    assert.equal(pictures[1].transitionIn.duration, sb.SCENE_TRANSITION_SECONDS)

    const dissolveFirst = sb.buildStoryboardTimeline(review.setSceneTransition(project, a, 'dissolve'))
    const first = dissolveFirst.project.timelines.at(-1)?.clips.filter((clip) => clip.type === 'video').sort((x, y) => x.startTime - y.startTime)[0]
    assert.equal(first?.transitionIn.type, 'none')
  })
})

describe('review MCP commands', () => {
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

  it('comment as Agent by default, refuse bad verdicts and transitions, report everything in get_project', async () => {
    // Bug: an agent's review is lost, misattributed, or reported wrongly.
    let project = makeProject(['Arrival'])
    project = generated(project, scene(project).id, 'one', 3)
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    const projects = {
      setProject: (id: string, next: Project) => { storage.writeProject(id, next) },
      createProject: () => { throw new Error('not used') },
    }
    const run = (op: string, args: Record<string, unknown>) => commands.runEditorCommand(projects, op, { project_id: project.id, ...args })
    const sceneId = scene(project).id

    const added = await run('add_scene_comment', { scene_id: sceneId, text: 'Lift the shadows.', at: 1.5 })
    await run('add_scene_comment', { scene_id: sceneId, text: 'Lovely light.', author: 'Director' })
    await run('resolve_scene_comment', { scene_id: sceneId, comment_id: added.comment_id })
    await run('set_version_verdict', { scene_id: sceneId, version: 1, verdict: 'approved', note: 'Clean.' })
    await run('set_scene_transition', { scene_id: sceneId, transition: 'fade-black' })
    await assert.rejects(run('set_version_verdict', { scene_id: sceneId, version: 1, verdict: 'great' }), /'verdict' must be one of/)
    await assert.rejects(run('set_scene_transition', { scene_id: sceneId, transition: 'wipe' }), /'transition' must be one of/)

    const listed = await run('get_project', {})
    const [reported] = listed.scenes as Record<string, unknown>[]
    assert.deepEqual(reported.comments, [
      { id: added.comment_id, author: 'Agent', text: 'Lift the shadows.', at: 1.5, resolved: true },
      { id: (reported.comments as { id: string }[])[1].id, author: 'Director', text: 'Lovely light.', at: null, resolved: false },
    ])
    assert.deepEqual(reported.version_reviews, [{ version: 1, verdict: 'approved', note: 'Clean.' }])
    assert.equal(reported.transition, 'fade-black')
    assert.deepEqual([reported.start, reported.end], [0, 3])
    assert.equal((reported.recent_history as string[]).at(-1), 'Transition set to Fade (black)')
  })
})

describe('projects from before Review', () => {
  it('open with empty review data and plain cuts', () => {
    // Bug: storyboards saved before this change fail to load.
    const project = model.normalizeProject({
      version: 2,
      id: 'old',
      name: 'Old storyboard',
      createdAt: 1,
      updatedAt: 1,
      bins: {},
      assets: [],
      timelines: [model.createDefaultTimeline()],
      scenes: [{ id: 'scene-1', title: 'Old scene', createdAt: 1 }],
      storyboard: { resolution: '720p' },
    })
    const [old] = project.scenes
    assert.deepEqual([old.comments, old.versionReviews, old.events, old.transition], [[], [], [], 'cut'])
    assert.equal(project.storyboard.fadeOut, false)
    assert.equal(project.storyboard.resolution, '720p')
  })
})
