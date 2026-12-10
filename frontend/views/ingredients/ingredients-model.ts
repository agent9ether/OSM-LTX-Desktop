/**
 * OSM: Ingredients library logic as pure functions on a project (no React, no IPC), shared by the
 * Ingredients page, the Storyboard and the MCP editor bridge.
 *
 * An ingredient is a reusable character, prop, wardrobe, location, vehicle or style: reference images,
 * a description, tags and a prompt snippet. Scenes list the ingredients they use (``scene.ingredientIds``).
 */
import {
  ingredientTypeValues,
  type Ingredient,
  type IngredientImage,
  type IngredientType,
  type Project,
  type Scene,
} from '../../types/project-model.ts'

export class IngredientError extends Error {}

export const INGREDIENT_TYPE_LABEL: Record<IngredientType, string> = {
  character: 'Character',
  prop: 'Product / Prop',
  wardrobe: 'Wardrobe',
  location: 'Location',
  vehicle: 'Vehicle',
  style: 'Style',
}

export const INGREDIENT_SECTION_LABEL: Record<IngredientType, string> = {
  character: 'Characters',
  prop: 'Products / Props',
  wardrobe: 'Wardrobe',
  location: 'Locations',
  vehicle: 'Vehicles',
  style: 'Style Ingredients',
}

const MAX_STRENGTH = 2
// The Ingredients IC-LoRA recipe's tuned strength.
const DEFAULT_STRENGTH = 1.35

function makeId(): string {
  return `ingredient-${Date.now()}-${Math.random().toString(36).slice(2, 11)}`
}

export function isIngredientType(value: string): value is IngredientType {
  return (ingredientTypeValues as readonly string[]).includes(value)
}

/** Tags trimmed, lowercased, without blanks or repeats. */
export function cleanTags(tags: readonly string[]): string[] {
  return [...new Set(tags.map((tag) => tag.trim().toLowerCase()).filter(Boolean))]
}

export function clampStrength(value: number): number {
  return Math.round(Math.max(0, Math.min(MAX_STRENGTH, value)) * 100) / 100
}

export interface IngredientFields {
  type: IngredientType
  name: string
  description?: string
  tags?: string[]
  promptSnippet?: string
  notes?: string
  strength?: number
  images?: IngredientImage[]
}

export function createIngredient(fields: IngredientFields): Ingredient {
  const name = fields.name.trim()
  if (!name) throw new IngredientError('An ingredient needs a name.')
  const now = Date.now()
  return {
    id: makeId(),
    type: fields.type,
    name,
    description: fields.description ?? '',
    tags: cleanTags(fields.tags ?? []),
    promptSnippet: fields.promptSnippet ?? '',
    notes: fields.notes ?? '',
    strength: clampStrength(fields.strength ?? DEFAULT_STRENGTH),
    images: [...(fields.images ?? [])],
    mainImageIndex: 0,
    versions: [],
    createdAt: now,
    updatedAt: now,
  }
}

export function findIngredient(project: Project, ingredientId: string): Ingredient {
  const ingredient = project.ingredients.find((candidate) => candidate.id === ingredientId)
  if (!ingredient) throw new IngredientError(`No ingredient '${ingredientId}' in this project.`)
  return ingredient
}

function withIngredients(project: Project, ingredients: Ingredient[], scenes: Scene[] = project.scenes): Project {
  return { ...project, ingredients, scenes, updatedAt: Date.now() }
}

function mapIngredient(project: Project, ingredientId: string, change: (ingredient: Ingredient) => Ingredient): Project {
  findIngredient(project, ingredientId)
  return withIngredients(project, project.ingredients.map((ingredient) =>
    ingredient.id === ingredientId ? { ...change(ingredient), updatedAt: Date.now() } : ingredient,
  ))
}

export function addIngredient(project: Project, ingredient: Ingredient): Project {
  return withIngredients(project, [...project.ingredients, ingredient])
}

export type IngredientEdit = Partial<Pick<Ingredient, 'type' | 'name' | 'description' | 'tags' | 'promptSnippet' | 'notes' | 'strength'>>

export function updateIngredient(project: Project, ingredientId: string, edit: IngredientEdit): Project {
  if (edit.name !== undefined && !edit.name.trim()) throw new IngredientError('An ingredient needs a name.')
  return mapIngredient(project, ingredientId, (ingredient) => ({
    ...ingredient,
    ...edit,
    ...(edit.name !== undefined ? { name: edit.name.trim() } : {}),
    ...(edit.tags !== undefined ? { tags: cleanTags(edit.tags) } : {}),
    ...(edit.strength !== undefined ? { strength: clampStrength(edit.strength) } : {}),
  }))
}

/** Remove an ingredient and unlink it from every scene. Its image files stay on disk. */
export function deleteIngredient(project: Project, ingredientId: string): Project {
  findIngredient(project, ingredientId)
  const scenes = project.scenes.map((scene) => ({
    ...scene,
    ingredientIds: scene.ingredientIds.filter((id) => id !== ingredientId),
    startFrameIngredientId: scene.startFrameIngredientId === ingredientId ? null : scene.startFrameIngredientId,
  }))
  return withIngredients(project, project.ingredients.filter((ingredient) => ingredient.id !== ingredientId), scenes)
}

// ---- images ---------------------------------------------------------------------------------

export function addIngredientImages(project: Project, ingredientId: string, images: IngredientImage[]): Project {
  return mapIngredient(project, ingredientId, (ingredient) => ({ ...ingredient, images: [...ingredient.images, ...images] }))
}

/** Remove image ``index``; the main image stays the same picture when it can. */
export function removeIngredientImage(project: Project, ingredientId: string, index: number): Project {
  return mapIngredient(project, ingredientId, (ingredient) => {
    if (!ingredient.images[index]) throw new IngredientError(`'${ingredient.name}' has no image ${index + 1}.`)
    const images = ingredient.images.filter((_, position) => position !== index)
    let main = ingredient.mainImageIndex
    if (index < main) main -= 1
    else if (index === main) main = 0
    return { ...ingredient, images, mainImageIndex: images.length ? Math.min(main, images.length - 1) : 0 }
  })
}

export function setMainImage(project: Project, ingredientId: string, index: number): Project {
  return mapIngredient(project, ingredientId, (ingredient) => {
    if (!ingredient.images[index]) throw new IngredientError(`'${ingredient.name}' has no image ${index + 1}.`)
    return { ...ingredient, mainImageIndex: index }
  })
}

export function mainImage(ingredient: Ingredient): IngredientImage | null {
  return ingredient.images[ingredient.mainImageIndex] ?? ingredient.images[0] ?? null
}

// ---- versions -------------------------------------------------------------------------------

/** Record the current description, snippet and images as the next version, with a note. */
export function saveIngredientVersion(project: Project, ingredientId: string, note: string): Project {
  return mapIngredient(project, ingredientId, (ingredient) => ({
    ...ingredient,
    versions: [...ingredient.versions, {
      number: ingredient.versions.length + 1,
      note: note.trim() || `Version ${ingredient.versions.length + 1}`,
      createdAt: Date.now(),
      description: ingredient.description,
      promptSnippet: ingredient.promptSnippet,
      images: [...ingredient.images],
    }],
  }))
}

/** Bring back a saved version's description, snippet and images (the history itself is kept). */
export function restoreIngredientVersion(project: Project, ingredientId: string, versionNumber: number): Project {
  return mapIngredient(project, ingredientId, (ingredient) => {
    const version = ingredient.versions.find((candidate) => candidate.number === versionNumber)
    if (!version) throw new IngredientError(`'${ingredient.name}' has no version ${versionNumber}.`)
    return {
      ...ingredient,
      description: version.description,
      promptSnippet: version.promptSnippet,
      images: [...version.images],
      mainImageIndex: 0,
    }
  })
}

// ---- scenes ---------------------------------------------------------------------------------

function mapScene(project: Project, sceneId: string, change: (scene: Scene) => Scene): Project {
  if (!project.scenes.some((scene) => scene.id === sceneId)) {
    throw new IngredientError(`No scene '${sceneId}' in this project.`)
  }
  return { ...project, scenes: project.scenes.map((scene) => (scene.id === sceneId ? change(scene) : scene)), updatedAt: Date.now() }
}

export function linkIngredient(project: Project, sceneId: string, ingredientId: string): Project {
  findIngredient(project, ingredientId)
  return mapScene(project, sceneId, (scene) =>
    scene.ingredientIds.includes(ingredientId) ? scene : { ...scene, ingredientIds: [...scene.ingredientIds, ingredientId] },
  )
}

export function unlinkIngredient(project: Project, sceneId: string, ingredientId: string): Project {
  return mapScene(project, sceneId, (scene) => ({
    ...scene,
    ingredientIds: scene.ingredientIds.filter((id) => id !== ingredientId),
    startFrameIngredientId: scene.startFrameIngredientId === ingredientId ? null : scene.startFrameIngredientId,
  }))
}

/** Start the scene from this ingredient's main image (linking it if needed), or from text when null. */
export function setStartFrame(project: Project, sceneId: string, ingredientId: string | null): Project {
  if (ingredientId === null) return mapScene(project, sceneId, (scene) => ({ ...scene, startFrameIngredientId: null }))
  const ingredient = findIngredient(project, ingredientId)
  if (!mainImage(ingredient)) throw new IngredientError(`'${ingredient.name}' has no image to start from. Add one first.`)
  const linked = linkIngredient(project, sceneId, ingredientId)
  return mapScene(linked, sceneId, (scene) => ({ ...scene, startFrameIngredientId: ingredientId }))
}

/** The scenes (in order, with their numbers) that use an ingredient. */
export function ingredientUsage(project: Project, ingredientId: string): { scene: Scene; number: number }[] {
  return project.scenes.flatMap((scene, index) =>
    scene.ingredientIds.includes(ingredientId) ? [{ scene, number: index + 1 }] : [],
  )
}

export function sceneIngredients(project: Project, scene: Scene): Ingredient[] {
  return scene.ingredientIds.flatMap((id) => project.ingredients.filter((ingredient) => ingredient.id === id))
}
