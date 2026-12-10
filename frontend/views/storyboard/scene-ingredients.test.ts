/**
 * OSM: how a storyboard scene with ingredients generates, and the Ingredients IC-LoRA prompt it sends.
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

const sb = await import('./storyboard-model.ts')
const ing = await import('../ingredients/ingredients-model.ts')
const model = await import('../../types/project-model.ts')

type Project = import('../../types/project-model.ts').Project
type IngredientType = import('../../types/project-model.ts').IngredientType

function makeProject(): Project {
  return model.normalizeProject({ id: 'p', name: 'Film', createdAt: 1, updatedAt: 1, assets: [], timelines: [model.createDefaultTimeline()] })
}

function withIngredient(project: Project, type: IngredientType, name: string, options: { image?: boolean; strength?: number; snippet?: string } = {}): [Project, string] {
  const ingredient = ing.createIngredient({
    type,
    name,
    promptSnippet: options.snippet ?? `${name} look`,
    strength: options.strength,
    images: options.image === false ? [] : [{ path: `C:/refs/${name}.png`, width: 1600, height: 900, createdAt: 1 }],
  })
  return [ing.addIngredient(project, ingredient), ingredient.id]
}

describe('scene generation mode', () => {
  it('prefers a start frame, then ingredient images (characters first, at most 10, strongest strength), then text', () => {
    // Bug: a scene generates the wrong way, loses its references, or runs the LoRA too weakly.
    let project = makeProject()
    let place: string, keeper: string, noImage: string
    ;[project, place] = withIngredient(project, 'location', 'Cliff', { strength: 1.0 })
    ;[project, keeper] = withIngredient(project, 'character', 'Jonas', { strength: 1.5 })
    ;[project, noImage] = withIngredient(project, 'prop', 'Map', { image: false })
    const scene = sb.createScene({ title: 'Arrival', prompt: 'He walks.' })
    project = sb.addScene(project, scene)

    assert.equal(sb.sceneGenerationMode(project, project.scenes[0]).kind, 'text')

    for (const id of [place, keeper, noImage]) project = ing.linkIngredient(project, scene.id, id)
    const mode = sb.sceneGenerationMode(project, project.scenes[0])
    assert.equal(mode.kind, 'ingredients')
    if (mode.kind !== 'ingredients') return
    assert.deepEqual(mode.references.map(({ ingredient }) => ingredient.name), ['Jonas', 'Cliff'])
    assert.equal(mode.strength, 1.5)

    project = ing.setStartFrame(project, scene.id, place)
    assert.equal(sb.sceneGenerationMode(project, project.scenes[0]).kind, 'start-frame')

    let crowd = makeProject()
    const ids: string[] = []
    for (let n = 0; n < 12; n += 1) {
      let id: string
      ;[crowd, id] = withIngredient(crowd, 'prop', `Prop ${n}`)
      ids.push(id)
    }
    crowd = sb.addScene(crowd, sb.createScene({ title: 'Busy', prompt: 'A table.', ingredientIds: ids }))
    const busy = sb.sceneGenerationMode(crowd, crowd.scenes[0])
    assert.equal(busy.kind === 'ingredients' ? busy.references.length : 0, 10)
  })
})

describe('Ingredients prompt', () => {
  it('labels panels by sheet position and role without names and speaks the dialog inside the scene', () => {
    // Bug: names or a Dialogue section get drawn as on-screen text, or the sheet shows instead of a scene.
    let project = makeProject()
    let place: string, keeper: string
    ;[project, place] = withIngredient(project, 'location', 'Coastal Lighthouse', { snippet: 'a white lighthouse on a cliff' })
    ;[project, keeper] = withIngredient(project, 'character', 'Jonas', { snippet: 'an old keeper, grey beard.' })
    const scene = sb.createScene({
      title: 'Arrival',
      prompt: 'He walks to the lighthouse at sunset',
      dialog: 'Jonas: "You are late again."\nThe sea is calm',
      ingredientIds: [place, keeper],
    })
    project = sb.addScene(project, scene)
    const mode = sb.sceneGenerationMode(project, project.scenes[0])
    assert.equal(mode.kind, 'ingredients')
    if (mode.kind !== 'ingredients') return

    const prompt = sb.ingredientsSheetPrompt(project.scenes[0], mode.references, '16:9')
    assert.equal(
      prompt,
      'Reference sheet: Left (Character): an old keeper, grey beard. Right (Setting): a white lighthouse on a cliff.\n\n' +
        'Generated video: He walks to the lighthouse at sunset. Jonas says: "You are late again." Someone says: "The sea is calm"',
    )
    assert.ok(!prompt.includes('Coastal Lighthouse'))
    assert.ok(!prompt.includes('Dialogue:'))
  })

  it('names panel positions exactly as the backend lays out the sheet', () => {
    // Bug: a label points at the wrong panel, so the model mixes up who is who.
    // Expected values: backend/services/features/video/reference_sheet.py layout_panels on a 16:9 canvas.
    assert.deepEqual(sb.sheetPanelPositions([16 / 9, 16 / 9], 16 / 9), ['Left', 'Right'])
    assert.deepEqual(sb.sheetPanelPositions([16 / 9, 1, 16 / 9], 16 / 9), ['Top Row', 'Bottom Row Right', 'Bottom Row Left'])
    assert.deepEqual(sb.sheetPanelPositions([1, 1, 1, 1], 16 / 9), ['Top Row Left', 'Top Row Right', 'Bottom Row Left', 'Bottom Row Right'])
    assert.deepEqual(
      sb.sheetPanelPositions([16 / 9, 0.75, 1, 16 / 9, 0.6], 16 / 9),
      ['Top Row Left', 'Bottom Row Center', 'Bottom Row Left', 'Top Row Right', 'Bottom Row Right'],
    )
  })
})
