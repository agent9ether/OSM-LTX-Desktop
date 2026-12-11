/** OSM: Character Swap rules for storyboard scenes (see scene-swap.ts). Pure, so they are testable. */
import type { Ingredient, Project, Scene } from '../../types/project-model'
import { mainImage, sceneIngredients } from '../ingredients/ingredients-model'

/** The scene's character ingredients that have a main image, which is what a swap needs. */
export function swappableCharacters(project: Project, scene: Scene): Ingredient[] {
  return sceneIngredients(project, scene).filter((ingredient) => ingredient.type === 'character' && mainImage(ingredient) !== null)
}

/** What OpenJutsu is told about the character: its prompt snippet, else its name. */
export function swapRole(ingredient: Ingredient): string {
  return (ingredient.promptSnippet.trim() || ingredient.name.trim()).slice(0, 200)
}
