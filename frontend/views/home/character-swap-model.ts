/** OSM: Character Swap form rules (see CharacterSwapPage.tsx). Pure, so they are testable. */

export const CHARACTER_SWAP_RESOLUTIONS = ['480p', '576p', '736p', '768p', '1080p'] as const
export type CharacterSwapResolution = (typeof CHARACTER_SWAP_RESOLUTIONS)[number]

/** OpenJutsu's shortest part of a video to swap (backend CHARACTER_SWAP_MIN_PART_SECONDS). */
export const MIN_PART_SECONDS = 2

/** Why a chosen part of the video cannot be swapped, or null when it can. */
export function swapPartError(start: number, length: number): string | null {
  if (!Number.isFinite(start) || start < 0) return 'The start must be 0 s or later.'
  if (!Number.isFinite(length) || length < MIN_PART_SECONDS) return `The part must be at least ${MIN_PART_SECONDS} s long.`
  return null
}

/** What to tell the user when a swap ends without a video. */
export function characterSwapFailureText(status: 'failed' | 'cancelled', reason: string | null): string {
  if (status === 'cancelled') return 'The swap was cancelled.'
  return reason ? `The swap failed: ${reason}` : 'The swap failed. Check that OpenJutsu and ComfyUI are running.'
}
