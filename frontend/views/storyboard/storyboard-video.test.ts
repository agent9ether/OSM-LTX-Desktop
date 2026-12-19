/**
 * OSM: storyboard scenes rendered with a ComfyUI video model (Wan, H3): which model a scene uses and
 * what it sends. Same resolve hook as scene-ingredients.test.ts (the modules import without extensions).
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
const video = await import('./storyboard-video.ts')
const ing = await import('../ingredients/ingredients-model.ts')
const model = await import('../../types/project-model.ts')

type Project = import('../../types/project-model.ts').Project
type ComfyVideoChoice = import('../../types/project-model.ts').ComfyVideoChoice
type Defaults = import('../home/video-studio-model.ts').VideoFamilyDefaults

const WAN_I2V: ComfyVideoChoice = { name: 'Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf', family: 'wan22-i2v', source: 'unet_gguf', label: 'Wan 2.2 I2V', fast: true }
const H3: ComfyVideoChoice = { name: 'MiniMax-H3-Ref2VA-Pruned-Q5_K_M.gguf', family: 'h3', source: 'unet_gguf', label: 'H3', fast: true }

function defaults(fields: Partial<Defaults>): Defaults {
  return {
    family: 'wan22-i2v', label: 'Wan 2.2 image-to-video 14B', width: 832, height: 480, fps: 16, durationSeconds: 5,
    maxSeconds: 7.5, steps: 20, cfg: 3.5, fastAvailable: true, fastSteps: 4, startFrame: 'required', references: 'none',
    usesNegativePrompt: true, hasAudio: false, ...fields,
  }
}
const T2V = defaults({ family: 'wan21-t2v', label: 'Wan 2.1 text-to-video 14B', startFrame: 'none' })
const H3_DEFAULTS = defaults({ family: 'h3', label: 'MiniMax H3', width: 544, height: 960, fps: 24, startFrame: 'optional', references: 'required', usesNegativePrompt: false, hasAudio: true })

function makeProject(): Project {
  return model.normalizeProject({ id: 'p', name: 'Film', createdAt: 1, updatedAt: 1, assets: [], timelines: [model.createDefaultTimeline()] })
}

function withCharacter(project: Project, name: string): [Project, string] {
  const ingredient = ing.createIngredient({
    type: 'character',
    name,
    promptSnippet: `${name} look`,
    images: [{ path: `C:/refs/${name}.png`, width: 1024, height: 1024, createdAt: 1 }],
  })
  return [ing.addIngredient(project, ingredient), ingredient.id]
}

function withScene(project: Project, fields: Parameters<typeof sb.createScene>[0] = {}): Project {
  return sb.addScene(project, sb.createScene({ title: 'Shot', prompt: 'She walks.', ...fields }))
}

describe('scene video model', () => {
  it("uses the scene's own model over the storyboard's, and the storyboard's over OSM's LTX", () => {
    // Bug: the precedence is reversed, so a per-scene choice is ignored or the storyboard's is lost.
    let project = withScene(makeProject())
    assert.equal(video.sceneVideoModel(project, project.scenes[0]), null)
    project = { ...project, storyboard: { ...project.storyboard, videoModel: WAN_I2V } }
    assert.deepEqual(video.sceneVideoModel(project, project.scenes[0]), WAN_I2V)
    project = sb.updateScene(project, project.scenes[0].id, { videoModel: H3 })
    assert.deepEqual(video.sceneVideoModel(project, project.scenes[0]), H3)
  })
})

describe('comfy scene inputs', () => {
  it('refuses a start frame for a text-only model and a missing one for image-to-video, with the way out', () => {
    // Bug: the job is queued anyway and fails in ComfyUI, or the scene silently drops its start frame.
    const project = withScene(makeProject())
    assert.throws(() => video.comfySceneInputs(project, project.scenes[0], T2V, 'C:/frames/start.png'), /text only: remove the scene's start frame/)
    assert.throws(() => video.comfySceneInputs(project, project.scenes[0], defaults({})), /starts from an image: set the scene's start frame/)
    assert.equal(video.comfySceneInputs(project, project.scenes[0], defaults({}), 'C:/frames/start.png').startFrame, 'C:/frames/start.png')
  })

  it('sends at most three H3 references, without repeating the start frame, in the portrait size of a 9:16 storyboard', () => {
    // Bug: H3 gets four references (ComfyUI refuses), the start frame twice, or a landscape clip for a vertical film.
    let project = makeProject()
    const ids: string[] = []
    for (const name of ['Mari', 'Dale', 'Jonas', 'Eva', 'Ana']) {
      let id: string
      ;[project, id] = withCharacter(project, name)
      ids.push(id)
    }
    project = { ...withScene(project, { ingredientIds: ids }), storyboard: { ...project.storyboard, aspectRatio: '9:16' } }
    const inputs = video.comfySceneInputs(project, project.scenes[0], H3_DEFAULTS, 'C:/refs/Mari.png')
    assert.deepEqual(inputs.references, ['C:/refs/Dale.png', 'C:/refs/Jonas.png', 'C:/refs/Eva.png'])
    assert.equal(inputs.startFrame, 'C:/refs/Mari.png')
    assert.deepEqual([inputs.width, inputs.height], [544, 960])
  })
})

describe('H3 clip length', () => {
  // Bug: a 20 s storyboard scene on H3 renders at 7.3 s instead of H3's 15 s maximum.
  it('renders a 20 s scene on H3 at 15 s', () => {
    let project = makeProject()
    let id: string
    ;[project, id] = withCharacter(project, 'Mei')
    project = withScene(project, { ingredientIds: [id], duration: 20 })
    const inputs = video.comfySceneInputs(project, project.scenes[0], { ...H3_DEFAULTS, maxSeconds: 15 }, 'C:/refs/Mei.png')
    assert.equal(inputs.durationSeconds, 15)
  })
})
