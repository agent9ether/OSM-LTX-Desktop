/** OSM: Images page rules (see ImageStudioPage.tsx). Pure, so they are testable. */

import type { components } from '../../generated/backend-openapi'

export type ImageStudioCatalog = components['schemas']['ImageStudioCatalogResponse']
export type ComfyModelEntry = components['schemas']['ComfyImageModelEntry']
export type FamilyDefaults = components['schemas']['ComfyImageFamilyDefaults']

/** OSM's own Z-Image Turbo, listed with ComfyUI's models. */
export const Z_IMAGE_ID = 'osm:z-image-turbo'
export const Z_IMAGE_MAX_LORAS = 4
export const COMFY_MAX_LORAS = 6
export const MAX_REFERENCES = 3
export const MAX_BATCH = 8

export const IMAGE_MIN_SIDE = 256
export const IMAGE_MAX_SIDE = 2048
const GRID = 16

export const ASPECTS = ['1:1', '9:16', '16:9', '2:3', '3:2', '4:5'] as const
export type Aspect = (typeof ASPECTS)[number]

/** A side the backend accepts: a multiple of 16 between 256 and 2048. */
export function snapSide(value: number): number {
  if (!Number.isFinite(value)) return 1024
  const snapped = Math.round(value / GRID) * GRID
  return Math.min(IMAGE_MAX_SIDE, Math.max(IMAGE_MIN_SIDE, snapped))
}

/** Width and height for an aspect, with the long side at ``longSide``. */
export function sizeForAspect(aspect: Aspect, longSide: number): { width: number; height: number } {
  const [w, h] = aspect.split(':').map(Number) as [number, number]
  const long = snapSide(longSide)
  return w >= h
    ? { width: long, height: snapSide((long * h) / w) }
    : { width: snapSide((long * w) / h), height: long }
}

/**
 * The seed of each image in a batch. A fixed seed counts up from the seed, so the batch is
 * repeatable and its images differ; no seed leaves each one random.
 */
export function batchSeeds(seed: number | null, count: number): (number | null)[] {
  const n = Math.min(MAX_BATCH, Math.max(1, Math.floor(count)))
  return Array.from({ length: n }, (_, index) => (seed === null ? null : (seed + index) % 0x1_0000_0000))
}

/** The typed seed, or null for random. A seed that is not a whole number 0..2^32-1 is random. */
export function parseSeed(text: string): number | null {
  const trimmed = text.trim()
  if (!/^\d+$/.test(trimmed)) return null
  const value = Number(trimmed)
  return value <= 0xffff_ffff ? value : null
}

/** Why the form cannot start, or null when it can. */
export function formError(input: {
  prompt: string
  modelId: string | null
  references: number
  referenceRule: 'none' | 'optional' | 'required'
  loras: { name: string }[]
}): string | null {
  if (input.modelId === null) return 'Choose a model.'
  if (input.prompt.trim().length === 0) return 'Write a prompt.'
  if (input.referenceRule === 'required' && input.references === 0) return 'Add the image to edit.'
  if (input.loras.some((lora) => lora.name === '')) return 'Choose a file for each LoRA, or remove the empty row.'
  return null
}

/** What to tell the user when an image ends without a file. */
export function imageFailureText(status: 'failed' | 'cancelled', reason: string | null): string {
  if (status === 'cancelled') return 'Cancelled.'
  return reason ? `Failed: ${reason}` : 'Failed. Check that ComfyUI is running, then try again.'
}

/** OSM: what a ComfyUI image runs with. Fast mode (a speed LoRA, e.g. Qwen Image 2.1 Turbo) sets its own
 * steps at cfg 1, only when the family has it installed; otherwise the typed steps and cfg. */
export function imageSampling(
  defaults: FamilyDefaults | null, fast: boolean, steps: number, cfg: number,
): { fast: boolean; steps: number; cfg: number } {
  if (fast && defaults?.fastAvailable && defaults.fastSteps) return { fast: true, steps: defaults.fastSteps, cfg: 1 }
  return { fast: false, steps, cfg }
}
