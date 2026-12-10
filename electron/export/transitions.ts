/**
 * Clip transitions for the native export, matching what the editor preview shows
 * (`frontend/views/editor/ProgramMonitor.tsx` and `video-editor-utils.ts`):
 *
 * - A dissolve joins clip A (transitionOut 'dissolve') to clip B (transitionIn 'dissolve') when B
 *   starts where A ends on the same track. It runs over A's last `duration` seconds, so the cut
 *   stays where it is and the film keeps its length; B is shown early from its handle (the source
 *   before its trimStart), or held on its first frame when it has none.
 * - fade-to-black / fade-to-white fade the clip's own edge from / to that colour.
 * - A wipe reveals the clip from black (in) or hides it to black (out). The preview names wipes by
 *   the edge the picture is revealed from, which is the opposite of ffmpeg's xfade names.
 */

export interface ExportTransition { type: string; duration: number }

export const NO_TRANSITION: ExportTransition = { type: 'none', duration: 0 }

/** The preview matches dissolve partners within this many seconds (ProgramMonitor getDissolveAtTime). */
export const DISSOLVE_JOIN_TOLERANCE = 0.05

/** Preview wipe type -> ffmpeg xfade transition that moves the edge the same way. */
export const XFADE_WIPE: Record<string, string> = {
  'wipe-left': 'wiperight',
  'wipe-right': 'wipeleft',
  'wipe-up': 'wipedown',
  'wipe-down': 'wipeup',
}

export function normalizeTransition(t: ExportTransition | undefined): ExportTransition {
  if (!t || t.type === 'none' || !(t.duration > 0)) return NO_TRANSITION
  return { type: t.type, duration: t.duration }
}

export function fadeColor(type: string): 'black' | 'white' | null {
  if (type === 'fade-to-black') return 'black'
  if (type === 'fade-to-white') return 'white'
  return null
}

interface Joinable {
  type: string; startTime: number; duration: number; trackIndex: number;
  transitionIn?: ExportTransition; transitionOut?: ExportTransition;
}

/**
 * Length of the dissolve from `a` into `b`, or 0 when they do not dissolve into each other.
 * Uses A's out duration like the preview, capped so it never runs longer than either clip.
 */
export function dissolveDuration(a: Joinable, b: Joinable): number {
  if (a.type !== 'video' && a.type !== 'image') return 0
  if (b.type !== 'video' && b.type !== 'image') return 0
  const out = normalizeTransition(a.transitionOut)
  const into = normalizeTransition(b.transitionIn)
  if (out.type !== 'dissolve' || into.type !== 'dissolve') return 0
  if (a.trackIndex !== b.trackIndex) return 0
  if (Math.abs(a.startTime + a.duration - b.startTime) >= DISSOLVE_JOIN_TOLERANCE) return 0
  return Math.min(out.duration, a.duration, b.duration)
}

export interface GainRamps { rampInStart: number; rampInEnd: number; rampOutStart: number; rampOutEnd: number }

/** Gain of a source at timeline time t: 0 -> 1 across the ramp in, 1 -> 0 across the ramp out. */
export function sourceGainAt(src: GainRamps, t: number): number {
  let gain = 1
  if (src.rampInEnd > src.rampInStart && t < src.rampInEnd) {
    gain = Math.min(gain, Math.max(0, (t - src.rampInStart) / (src.rampInEnd - src.rampInStart)))
  }
  if (src.rampOutEnd > src.rampOutStart && t > src.rampOutStart) {
    gain = Math.min(gain, Math.max(0, (src.rampOutEnd - t) / (src.rampOutEnd - src.rampOutStart)))
  }
  return gain
}

export interface AudioJoinable extends Joinable { trimStart: number; speed: number; reversed: boolean }

/**
 * Where picture clips dissolve, crossfade their sound with the picture: the outgoing clip ramps
 * out over the dissolve and the incoming clip ramps in, starting early from its handle (source
 * before trimStart) when it has one. Without a handle there is nothing to play before the cut,
 * so the incoming sound starts at the cut.
 */
export function dissolveAudioPlan<C extends AudioJoinable>(clips: C[]): Map<C, { preRoll: number; rampIn: number; rampOut: number }> {
  const plan = new Map<C, { preRoll: number; rampIn: number; rampOut: number }>()
  const entry = (c: C) => {
    let e = plan.get(c)
    if (!e) { e = { preRoll: 0, rampIn: 0, rampOut: 0 }; plan.set(c, e) }
    return e
  }
  for (const a of clips) {
    for (const b of clips) {
      if (a === b) continue
      const d = dissolveDuration(a, b)
      if (d <= 0) continue
      entry(a).rampOut = d
      const handle = b.type === 'video' && !b.reversed ? Math.min(d, b.trimStart / b.speed) : 0
      const e = entry(b)
      e.rampIn = d
      e.preRoll = handle
    }
  }
  return plan
}
