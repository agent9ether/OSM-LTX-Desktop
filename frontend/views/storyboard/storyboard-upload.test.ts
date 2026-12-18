/**
 * OSM: uploading your own videos and images to the storyboard (storyboard-upload.ts), with the file
 * copy and the length probe faked.
 */
import assert from 'node:assert/strict'
import { register } from 'node:module'
import { describe, it } from 'node:test'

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
const upload = await import('./storyboard-upload.ts')
const model = await import('../../types/project-model.ts')

type Project = import('../../types/project-model.ts').Project
type UploadDeps = import('./storyboard-upload.ts').UploadDeps

function makeProject(): Project {
  const timeline = model.createDefaultTimeline('My edit')
  return model.normalizeProject({
    id: 'project-1', name: 'Film', createdAt: 1, updatedAt: 1, assets: [], timelines: [timeline], activeTimelineId: timeline.id,
  })
}

function withScene(): [Project, string] {
  const scene = sb.createScene({ title: 'Arrival' })
  return [sb.addScene(makeProject(), scene), scene.id]
}

/** Copies land in the project folder under the same name; lengths come from ``seconds``. */
function fakeDeps(seconds: Record<string, number> = {}, missing: string[] = []): UploadDeps & { copies: string[] } {
  const copies: string[] = []
  return {
    copies,
    copy: async (path) => {
      copies.push(path)
      if (missing.includes(path)) return null
      const name = path.split(/[\\/]/).pop()!
      return { path: `C:/project/${name}`, smallThumbnailPath: `C:/project/${name}.jpg`, width: 832, height: 480 }
    },
    duration: async (path) => seconds[path.split('/').pop()!] ?? 4,
    now: () => 1000,
  }
}

function versions(project: Project, sceneId: string): { paths: string[]; current: string | null } {
  const scene = sb.findScene(project, sceneId)
  return {
    paths: sb.sceneVersions(project, scene).map((version) => version.take.path),
    current: sb.currentVersion(project, scene)?.path ?? null,
  }
}

describe('uploadSceneVersion', () => {
  it('makes an uploaded video version 1 of a scene with none', async () => {
    // Bug (2): the uploaded file is copied but the scene still shows no version.
    const [project, sceneId] = withScene()
    const change = await upload.uploadSceneVersion(sceneId, 'D:/clips/take1.mp4', fakeDeps())
    assert.deepEqual(versions(change(project), sceneId), { paths: ['C:/project/take1.mp4'], current: 'C:/project/take1.mp4' })
  })

  it('adds an upload as the newest version and keeps the earlier ones', async () => {
    // Bug (3): uploading replaces the scene's generated versions.
    const [project, sceneId] = withScene()
    const deps = fakeDeps()
    const first = (await upload.uploadSceneVersion(sceneId, 'D:/clips/take1.mp4', deps))(project)
    const second = (await upload.uploadSceneVersion(sceneId, 'D:/clips/take2.mp4', deps))(first)
    assert.deepEqual(versions(second, sceneId), {
      paths: ['C:/project/take1.mp4', 'C:/project/take2.mp4'], current: 'C:/project/take2.mp4',
    })
  })

  it('does not add the same file twice', async () => {
    // Bug (4): uploading the same video again lists it as two versions.
    const [project, sceneId] = withScene()
    const change = await upload.uploadSceneVersion(sceneId, 'D:/clips/take1.mp4', fakeDeps())
    assert.deepEqual(versions(change(change(project)), sceneId).paths, ['C:/project/take1.mp4'])
  })
})

describe('uploadStartImage', () => {
  it('adds the image as an ingredient and makes it the start frame', async () => {
    // Bug (5): the image is copied but the scene still generates from text.
    const [project, sceneId] = withScene()
    const changed = (await upload.uploadStartImage(sceneId, 'D:/stills/tub.png', fakeDeps()))(project)
    const scene = sb.findScene(changed, sceneId)
    const ingredient = changed.ingredients.find((candidate) => candidate.id === scene.startFrameIngredientId)
    assert.ok(ingredient)
    assert.equal(ingredient.images[0].path, 'C:/project/tub.png')
    assert.equal(sb.sceneStartImage(changed, scene)?.path, 'C:/project/tub.png')
  })
})

describe('importScenes', () => {
  it('makes one scene per video, in order, named from the file, with a snapped length and the video as version 1', async () => {
    // Bug (6): imported videos arrive out of order, untitled, at a length the generator cannot use, or without their video.
    const project = makeProject()
    const change = await upload.importScenes(['D:/clips/02 Kiss.mp4', 'D:/clips/01 Arrive.mov'], fakeDeps({ '02 Kiss.mp4': 6.9, '01 Arrive.mov': 2.2 }))
    const changed = change(project)
    assert.deepEqual(changed.scenes.map((scene) => [scene.title, scene.duration]), [['02 Kiss', 6], ['01 Arrive', 2]])
    assert.deepEqual(changed.scenes.map((scene) => versions(changed, scene.id).paths), [['C:/project/02 Kiss.mp4'], ['C:/project/01 Arrive.mov']])
  })
})

describe('upload checks', () => {
  it('refuses a video as a start image and an image as a version, and copies nothing', async () => {
    // Bug (7): a wrong file type is copied in and attached, and the scene cannot generate or play.
    const [, sceneId] = withScene()
    const deps = fakeDeps()
    await assert.rejects(upload.uploadStartImage(sceneId, 'D:/clips/take1.mp4', deps), /not an image/)
    await assert.rejects(upload.uploadSceneVersion(sceneId, 'D:/stills/tub.png', deps), /not a video/)
    await assert.rejects(upload.importScenes(['D:/clips/a.mp4', 'D:/stills/tub.png'], deps), /not a video/)
    assert.deepEqual(deps.copies, [])
  })

  it('a file that fails to copy leaves the storyboard unchanged', async () => {
    // Bug (8): half an import lands, or a scene points at a file that is not in the project.
    const deps = fakeDeps({}, ['D:/clips/b.mp4'])
    await assert.rejects(upload.importScenes(['D:/clips/a.mp4', 'D:/clips/b.mp4'], deps), /Could not copy 'b.mp4'/)
    const [, sceneId] = withScene()
    await assert.rejects(upload.uploadSceneVersion(sceneId, 'D:/clips/b.mp4', deps), /Could not copy/)
  })
})
