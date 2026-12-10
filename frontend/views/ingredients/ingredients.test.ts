/**
 * OSM: the Ingredients library's project logic, the scene prompt it feeds, and its MCP commands.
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

const ing = await import('./ingredients-model.ts')
const sb = await import('../storyboard/storyboard-model.ts')
const model = await import('../../types/project-model.ts')
const storage = await import('../../lib/project-storage.ts')
const commands = await import('../editor/editor-bridge-commands.ts')

type Project = import('../../types/project-model.ts').Project
type IngredientImage = import('../../types/project-model.ts').IngredientImage

function image(name: string): IngredientImage {
  return { path: `C:/refs/${name}.png`, smallThumbnailPath: `C:/refs/${name}_small.png`, createdAt: 1 }
}

function makeProject(sceneTitles: string[] = []): Project {
  const timeline = model.createDefaultTimeline()
  let project = model.normalizeProject({
    id: 'project-1',
    name: 'Film',
    createdAt: 1,
    updatedAt: 1,
    assets: [],
    timelines: [timeline],
    activeTimelineId: timeline.id,
  })
  for (const title of sceneTitles) project = sb.addScene(project, sb.createScene({ title, prompt: `${title} shot.` }))
  return project
}

/** A project with one ingredient (and scenes); returns it, the ingredient id and the scene ids. */
function withIngredient(fields: Partial<Parameters<typeof ing.createIngredient>[0]> = {}, scenes: string[] = []): [Project, string, string[]] {
  const ingredient = ing.createIngredient({ type: 'character', name: 'Eva', ...fields })
  const project = ing.addIngredient(makeProject(scenes), ingredient)
  return [project, ingredient.id, project.scenes.map((scene) => scene.id)]
}

const scene = (project: Project, id: string) => sb.findScene(project, id)

describe('ingredient basics', () => {
  it('needs a name, cleans tags and keeps strength between 0 and 2', () => {
    // Bug: blank names, duplicate or messy tags, or strengths the LoRA cannot use.
    assert.throws(() => ing.createIngredient({ type: 'prop', name: '   ' }), /needs a name/)
    const made = ing.createIngredient({ type: 'prop', name: '  Camera kit ', tags: ['Gear', 'gear ', ' ', 'VLOG'], strength: 3 })
    assert.equal(made.name, 'Camera kit')
    assert.deepEqual(made.tags, ['gear', 'vlog'])
    assert.equal(made.strength, 2)

    let [project, id] = withIngredient({ promptSnippet: 'red jacket' })
    project = ing.updateIngredient(project, id, { strength: -1, tags: ['Hero', 'hero'] })
    const updated = ing.findIngredient(project, id)
    assert.equal(updated.strength, 0)
    assert.deepEqual(updated.tags, ['hero'])
    assert.equal(updated.promptSnippet, 'red jacket')
    assert.throws(() => ing.updateIngredient(project, id, { name: '' }), /needs a name/)
  })
})

describe('reference images', () => {
  it('keeps the main image on the same picture when images are removed', () => {
    // Bug: a scene's start frame silently switches to another picture.
    let [project, id] = withIngredient({ images: [image('a'), image('b'), image('c')] })
    project = ing.setMainImage(project, id, 2)
    project = ing.removeIngredientImage(project, id, 0)
    assert.equal(ing.mainImage(ing.findIngredient(project, id))?.path, 'C:/refs/c.png')

    project = ing.removeIngredientImage(project, id, 1)
    assert.equal(ing.mainImage(ing.findIngredient(project, id))?.path, 'C:/refs/b.png')
    project = ing.removeIngredientImage(project, id, 0)
    assert.equal(ing.mainImage(ing.findIngredient(project, id)), null)
    assert.throws(() => ing.setMainImage(project, id, 0), /has no image 1/)
  })
})

describe('deleting an ingredient', () => {
  it('unlinks it from every scene and clears start frames that used it', () => {
    // Bug: scenes keep pointing at an ingredient that no longer exists.
    let [project, id, [a, b]] = withIngredient({ images: [image('eva')] }, ['A', 'B'])
    const other = ing.createIngredient({ type: 'location', name: 'Cliff' })
    project = ing.addIngredient(project, other)
    project = ing.setStartFrame(project, a, id)
    project = ing.linkIngredient(project, b, id)
    project = ing.linkIngredient(project, b, other.id)

    project = ing.deleteIngredient(project, id)
    assert.deepEqual(project.ingredients.map((candidate) => candidate.name), ['Cliff'])
    assert.deepEqual(scene(project, a).ingredientIds, [])
    assert.equal(scene(project, a).startFrameIngredientId, null)
    assert.deepEqual(scene(project, b).ingredientIds, [other.id])
  })
})

describe('ingredient versions', () => {
  it('saves and restores the description, snippet and images, and refuses an unknown version', () => {
    // Bug: restoring an older look loses data or restores the wrong one.
    let [project, id] = withIngredient({ description: 'v1 look', promptSnippet: 'short hair', images: [image('one')] })
    project = ing.saveIngredientVersion(project, id, 'first look')
    project = ing.updateIngredient(project, id, { description: 'v2 look', promptSnippet: 'long hair' })
    project = ing.addIngredientImages(project, id, [image('two')])
    project = ing.saveIngredientVersion(project, id, '  ')

    const saved = ing.findIngredient(project, id).versions
    assert.deepEqual(saved.map((version) => [version.number, version.note]), [[1, 'first look'], [2, 'Version 2']])

    project = ing.restoreIngredientVersion(project, id, 1)
    const restored = ing.findIngredient(project, id)
    assert.equal(restored.description, 'v1 look')
    assert.equal(restored.promptSnippet, 'short hair')
    assert.deepEqual(restored.images.map((picture) => picture.path), ['C:/refs/one.png'])
    assert.equal(restored.versions.length, 2)
    assert.throws(() => ing.restoreIngredientVersion(project, id, 9), /has no version 9/)
  })
})

describe('linking to scenes', () => {
  it('links once, needs an image for a start frame, unlinking clears it, usage is in scene order', () => {
    // Bug: duplicate links, a start frame with no picture, or one left behind after unlinking.
    let [project, id, [a, b, c]] = withIngredient({}, ['A', 'B', 'C'])
    project = ing.linkIngredient(project, c, id)
    project = ing.linkIngredient(project, c, id)
    project = ing.linkIngredient(project, a, id)
    assert.deepEqual(scene(project, c).ingredientIds, [id])
    assert.deepEqual(ing.ingredientUsage(project, id).map(({ number }) => number), [1, 3])

    assert.throws(() => ing.setStartFrame(project, b, id), /no image to start from/)
    project = ing.addIngredientImages(project, id, [image('eva')])
    project = ing.setStartFrame(project, b, id)
    assert.equal(scene(project, b).startFrameIngredientId, id)
    assert.deepEqual(scene(project, b).ingredientIds, [id])
    assert.equal(sb.sceneStartImage(project, scene(project, b))?.path, 'C:/refs/eva.png')

    project = ing.unlinkIngredient(project, b, id)
    assert.equal(scene(project, b).startFrameIngredientId, null)
    assert.equal(sb.sceneStartImage(project, scene(project, b)), null)
  })
})

describe('scene prompt with ingredients', () => {
  it('adds linked snippets as separate sentences between the prompt and the dialog', () => {
    // Bug: snippets run together, unlinked ones leak in, or the dialog moves.
    let project = makeProject(['Lamp'])
    const keeper = ing.createIngredient({ type: 'character', name: 'Jonas', promptSnippet: 'grey beard, flat cap' })
    const room = ing.createIngredient({ type: 'location', name: 'Lamp room', promptSnippet: 'stone walls.' })
    const unused = ing.createIngredient({ type: 'prop', name: 'Map', promptSnippet: 'old map' })
    const blank = ing.createIngredient({ type: 'style', name: 'Look', promptSnippet: '  ' })
    for (const item of [keeper, room, unused, blank]) project = ing.addIngredient(project, item)
    const sceneId = project.scenes[0].id
    project = sb.updateScene(project, sceneId, { dialog: 'Jonas: "Late."' })
    for (const item of [keeper, room, blank]) project = ing.linkIngredient(project, sceneId, item.id)

    const prompt = sb.scenePrompt(scene(project, sceneId), project.ingredients)
    assert.equal(
      prompt,
      'Lamp shot.\n\nDetails: Jonas (character): grey beard, flat cap. Lamp room (location): stone walls.\n\nDialogue: Jonas: "Late."',
    )
  })
})

describe('ingredient MCP commands', () => {
  let copied: string[] = []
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
    copied = []
    // The Electron bridge copies a file into the project folder and makes its thumbnails.
    Object.defineProperty(globalThis, 'window', {
      configurable: true,
      value: {
        electronAPI: {
          addVisualAssetToProject: async ({ srcPath }: { srcPath: string }) => {
            copied.push(srcPath)
            return { success: true, path: `C:/project/${srcPath.split('/').pop()}`, bigThumbnailPath: 'big.png', smallThumbnailPath: 'small.png', width: 64, height: 64 }
          },
        },
      },
    })
  })

  it('refuses bad types and non-images before copying, links and sets start frames, reports usage', async () => {
    // Bug: an agent creates broken ingredients or half-copied image sets.
    const project = makeProject(['Arrival', 'Keeper'])
    storage.writeProject(project.id, project)
    storage.writeProjectIds([project.id])
    const projects = {
      setProject: (id: string, next: Project) => { storage.writeProject(id, next) },
      createProject: () => { throw new Error('not used') },
    }
    const run = (op: string, args: Record<string, unknown>) => commands.runEditorCommand(projects, op, { project_id: project.id, ...args })

    await assert.rejects(run('add_ingredient', { type: 'dragon', name: 'Smaug' }), /'type' must be one of/)
    await assert.rejects(run('add_ingredient', { type: 'character', name: 'Eva', image_paths: ['C:/refs/eva.png', 'C:/clips/eva.mp4'] }), /is not an image/)
    assert.deepEqual(copied, [])
    assert.equal(storage.readProject(project.id)?.ingredients.length, 0)

    const created = await run('add_ingredient', { type: 'character', name: 'Eva', tags: ['Hero'], prompt_snippet: 'red coat', image_paths: ['C:/refs/eva.png'] })
    const [arrival, keeper] = project.scenes
    await run('link_ingredient', { scene_id: arrival.id, ingredient_id: created.ingredient_id })
    await run('set_scene_start_frame', { scene_id: keeper.id, ingredient_id: created.ingredient_id })

    const listed = await run('get_project', {})
    const [eva] = listed.ingredients as Record<string, unknown>[]
    assert.equal(eva.name, 'Eva')
    assert.deepEqual(eva.tags, ['hero'])
    assert.equal(eva.images, 1)
    assert.equal(eva.main_image, 'C:/project/eva.png')
    assert.deepEqual(eva.used_in_scenes, [1, 2])
    const saved = storage.readProject(project.id)
    assert.equal(saved?.scenes[1].startFrameIngredientId, created.ingredient_id)
  })
})

describe('projects from before ingredients', () => {
  it('open with no ingredients, and their scenes with no links or start frame', () => {
    // Bug: storyboards made before this change fail to load.
    const project = model.normalizeProject({
      version: 2,
      id: 'old',
      name: 'Storyboard only',
      createdAt: 1,
      updatedAt: 1,
      bins: {},
      assets: [],
      timelines: [model.createDefaultTimeline()],
      scenes: [{ id: 'scene-1', title: 'Old scene', createdAt: 1 }],
    })
    assert.deepEqual(project.ingredients, [])
    assert.deepEqual(project.scenes[0].ingredientIds, [])
    assert.equal(project.scenes[0].startFrameIngredientId, null)
  })
})
