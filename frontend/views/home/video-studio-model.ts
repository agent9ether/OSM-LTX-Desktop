/** OSM: Videos page rules (see VideoStudioPage.tsx). Pure, so they are testable. */

import type { components } from '../../generated/backend-openapi'

export type VideoStudioCatalog = components['schemas']['VideoStudioCatalogResponse']
export type VideoModelEntry = components['schemas']['ComfyVideoModelEntry']
export type VideoFamilyDefaults = components['schemas']['ComfyVideoFamilyDefaults']
export type VideoFamily = VideoFamilyDefaults['family']

export const VIDEO_MAX_LORAS = 4
export const VIDEO_MIN_SECONDS = 1

export type Orientation = 'portrait' | 'landscape'

export function videoModelKey(entry: VideoModelEntry): string {
  return `${entry.source}:${entry.name}`
}

/** The family's size turned to the chosen orientation (long side stays the family's). */
export function videoSize(defaults: VideoFamilyDefaults, orientation: Orientation): { width: number; height: number } {
  const long = Math.max(defaults.width, defaults.height)
  const short = Math.min(defaults.width, defaults.height)
  return orientation === 'portrait' ? { width: short, height: long } : { width: long, height: short }
}

/** The references after adding `added`: no repeats, at most what the family takes (H3 3, LTX multi-subject 5). */
export function addReferences(current: string[], added: string[], defaults: VideoFamilyDefaults): string[] {
  return [...current, ...added.filter((path) => !current.includes(path))].slice(0, defaults.maxReferences)
}

/** The background choice that still holds: one of the references, on a family with a background slot. */
export function keepBackground(background: string | null, references: string[], defaults: VideoFamilyDefaults | null): string | null {
  if (background === null || defaults === null || !defaults.backgroundSlot) return null
  return references.includes(background) ? background : null
}

/** What to send: the background reference goes to its own slot, the rest stay subjects in order. */
export function referenceInputs(
  references: string[], background: string | null, defaults: VideoFamilyDefaults | null,
): { subjects: string[]; background: string | null } {
  const kept = keepBackground(background, references, defaults)
  return { subjects: references.filter((path) => path !== kept), background: kept }
}

/** Whether this reference can be given a voice: one of the first `voiceSlots` subjects (the background does not count). */
export function canHaveVoice(
  path: string, references: string[], background: string | null, defaults: VideoFamilyDefaults | null,
): boolean {
  const slots = defaults?.voiceSlots ?? 0
  const index = referenceInputs(references, background, defaults).subjects.indexOf(path)
  return index >= 0 && index < slots
}

/** The voices to send: each subject's number among the subjects, for the images that still have one. */
export function voiceInputs(
  references: string[], background: string | null, voices: Record<string, string>, defaults: VideoFamilyDefaults | null,
): { subject: number; path: string }[] {
  const slots = defaults?.voiceSlots ?? 0
  return referenceInputs(references, background, defaults).subjects
    .slice(0, slots)
    .flatMap((image, index) => (voices[image] ? [{ subject: index + 1, path: voices[image] }] : []))
}

/** A length the family can make, in seconds. */
export function clampSeconds(seconds: number, defaults: VideoFamilyDefaults): number {
  if (!Number.isFinite(seconds)) return defaults.durationSeconds
  return Math.min(defaults.maxSeconds, Math.max(VIDEO_MIN_SECONDS, Math.round(seconds * 10) / 10))
}

/** Why the form cannot start, or null when it can. */
export function videoFormError(input: {
  prompt: string
  model: VideoModelEntry | null
  defaults: VideoFamilyDefaults | null
  startFrame: string | null
  references: number
  loras: { name: string }[]
}): string | null {
  if (input.model === null || input.defaults === null) return 'Choose a model.'
  if (input.prompt.trim().length === 0) return 'Write a prompt.'
  if (input.defaults.startFrame === 'required' && input.startFrame === null) return 'Add the start frame.'
  if (input.defaults.references === 'required' && input.references === 0) return 'Add at least one reference image.'
  if (input.loras.some((lora) => lora.name === '')) return 'Choose a file for each LoRA, or remove the empty row.'
  return null
}

/** A rough wait to show before the job starts, so a 10-minute model is no surprise. */
export function expectedWait(defaults: VideoFamilyDefaults, fast: boolean): string {
  const quick = fast && defaults.fastAvailable
  if (defaults.family === 'h3') return 'About 3–4 minutes per clip once loaded'
  if (defaults.family === 'wan22-ti2v') return 'A few minutes per clip'
  return quick ? 'A few minutes per clip' : 'Often 10 minutes or more per clip'
}
