/**
 * OSM: Character Swap rules: the Home form's part checks and failure text, and which storyboard
 * ingredients a scene can swap to and what OpenJutsu is told about them.
 *
 * The editor modules import each other without file extensions (Vite resolves them), so this file
 * registers a resolve hook that adds ``.ts`` before loading them.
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

const form = await import('../home/character-swap-model.ts')
const swap = await import('./scene-swap-model.ts')
const sb = await import('./storyboard-model.ts')
const ing = await import('../ingredients/ingredients-model.ts')
const model = await import('../../types/project-model.ts')

type Project = import('../../types/project-model.ts').Project
type IngredientType = import('../../types/project-model.ts').IngredientType

function makeProject(): Project {
  return model.normalizeProject({ id: 'p', name: 'Film', createdAt: 1, updatedAt: 1, assets: [], timelines: [model.createDefaultTimeline()] })
}

function withIngredient(project: Project, type: IngredientType, name: string, options: { image?: boolean; snippet?: string } = {}): [Project, string] {
  const ingredient = ing.createIngredient({
    type,
    name,
    promptSnippet: options.snippet ?? '',
    images: options.image === false ? [] : [{ path: `C:/refs/${name}.png`, width: 800, height: 800, createdAt: 1 }],
  })
  return [ing.addIngredient(project, ingredient), ingredient.id]
}

describe('Character Swap form', () => {
  it('refuses a part shorter than OpenJutsu takes or starting before 0, and accepts a 2 s part', () => {
    // Bug: the form sends a part OpenJutsu refuses, or blocks a valid one.
    assert.equal(form.swapPartError(0, 2), null)
    assert.equal(form.swapPartError(4.5, 6), null)
    assert.match(form.swapPartError(0, 1.5) ?? '', /at least 2 s/)
    assert.match(form.swapPartError(-1, 3) ?? '', /0 s or later/)
    assert.match(form.swapPartError(Number.NaN, 3) ?? '', /0 s or later/)
  })

  it("shows OpenJutsu's reason for a failure, and a hint when there is none", () => {
    // Bug: the user sees only an error code and cannot tell what to fix.
    assert.equal(form.characterSwapFailureText('failed', 'Remote Qwen3-VL failed'), 'The swap failed: Remote Qwen3-VL failed')
    assert.match(form.characterSwapFailureText('failed', null), /OpenJutsu and ComfyUI are running/)
    assert.equal(form.characterSwapFailureText('cancelled', 'ignored'), 'The swap was cancelled.')
  })
})

describe('Storyboard Character Swap', () => {
  it("offers only the scene's character ingredients that have a main image", () => {
    // Bug: the dropdown offers a prop, an unlinked character, or one with no image to send.
    let project = makeProject()
    let lion: string, faceless: string, prop: string, outsider: string
    ;[project, lion] = withIngredient(project, 'character', 'Lioness')
    ;[project, faceless] = withIngredient(project, 'character', 'Ghost', { image: false })
    ;[project, prop] = withIngredient(project, 'prop', 'Cup')
    ;[project, outsider] = withIngredient(project, 'character', 'Stranger')
    const scene = sb.createScene({ title: 'Cafe', prompt: 'She sits.' })
    project = sb.addScene(project, scene)
    for (const id of [lion, faceless, prop]) project = ing.linkIngredient(project, scene.id, id)
    const offered = swap.swappableCharacters(project, project.scenes[0]).map((ingredient) => ingredient.id)
    assert.deepEqual(offered, [lion])
    assert.ok(!offered.includes(outsider))
  })

  it("tells OpenJutsu the character's prompt snippet, else its name, within 200 characters", () => {
    // Bug: the role is empty, carries stray spaces, or is longer than OpenJutsu accepts.
    let project = makeProject()
    let described: string, named: string, wordy: string
    ;[project, described] = withIngredient(project, 'character', 'Lioness', { snippet: '  a lioness in a purple fur coat ' })
    ;[project, named] = withIngredient(project, 'character', ' Eva ')
    ;[project, wordy] = withIngredient(project, 'character', 'Bard', { snippet: 'x'.repeat(250) })
    const find = (id: string) => ing.findIngredient(project, id)
    assert.equal(swap.swapRole(find(described)), 'a lioness in a purple fur coat')
    assert.equal(swap.swapRole(find(named)), 'Eva')
    assert.equal(swap.swapRole(find(wordy)).length, 200)
  })
})
