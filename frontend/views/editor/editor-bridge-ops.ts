/**
 * OSM: editor commands from the MCP bridge, as pure functions on the editor state.
 *
 * They reuse the editor's own actions (insert, split, delete, overlap handling), so an agent's edit
 * behaves like the same edit made with the mouse. Each throws EditorBridgeError with a message the
 * agent can act on when the request does not fit the timeline.
 */
import type { Asset, Timeline, TimelineClip, Track } from '../../types/project-model'
import type { EditorState } from './editor-state'
import {
  deleteClips,
  insertAssetsToTimeline,
  splitClipsAtTime,
  switchActiveTimeline,
  undo,
} from './editor-actions'
import { selectActiveTimeline, selectAssets } from './editor-selectors'
import { resolveOverlaps } from './video-editor-utils'

export class EditorBridgeError extends Error {}

// Shortest clip a trim may leave, the same floor splitting uses.
const MIN_CLIP_SECONDS = 0.1
// Rounding slack when a trim must fit the source media.
const EPSILON = 1e-3

export interface ArgReader {
  string(name: string): string
  optionalString(name: string): string | undefined
  optionalNumber(name: string): number | undefined
  number(name: string): number
  stringList(name: string): string[]
}

export function readArgs(args: Record<string, unknown>): ArgReader {
  const fail = (name: string, kind: string): never => {
    throw new EditorBridgeError(`'${name}' must be ${kind}.`)
  }
  return {
    string: (name) => {
      const value = args[name]
      return typeof value === 'string' && value.length > 0 ? value : fail(name, 'a non-empty string')
    },
    optionalString: (name) => {
      const value = args[name]
      if (value === undefined || value === null) return undefined
      return typeof value === 'string' ? value : fail(name, 'a string')
    },
    optionalNumber: (name) => {
      const value = args[name]
      if (value === undefined || value === null) return undefined
      return typeof value === 'number' && Number.isFinite(value) ? value : fail(name, 'a number')
    },
    number: (name) => {
      const value = args[name]
      return typeof value === 'number' && Number.isFinite(value) ? value : fail(name, 'a number')
    },
    stringList: (name) => {
      const value = args[name]
      if (!Array.isArray(value) || value.length === 0 || !value.every((item) => typeof item === 'string')) {
        return fail(name, 'a non-empty list of strings')
      }
      return value as string[]
    },
  }
}

// ---- describing a project -------------------------------------------------------------------

const round = (value: number): number => Math.round(value * 1000) / 1000

function assetName(asset: Asset | null | undefined): string | null {
  if (!asset) return null
  const file = asset.path.split(/[\\/]/).pop() ?? asset.path
  return asset.prompt && !asset.prompt.startsWith('Imported: ') ? asset.prompt.slice(0, 80) : file
}

export function describeTimeline(timeline: Timeline, assets: Asset[], active: boolean): Record<string, unknown> {
  const byId = new Map(assets.map((asset) => [asset.id, asset]))
  const clips = [...timeline.clips].sort((a, b) => a.trackIndex - b.trackIndex || a.startTime - b.startTime)
  return {
    id: timeline.id,
    name: timeline.name,
    active,
    duration: round(clips.reduce((end, clip) => Math.max(end, clip.startTime + clip.duration), 0)),
    tracks: timeline.tracks.map((track, index) => ({
      index,
      name: track.name,
      kind: track.type === 'subtitle' ? 'subtitle' : (track.kind ?? 'video'),
      locked: track.locked,
      muted: track.muted,
    })),
    clips: clips.map((clip) => {
      const asset = (clip.assetId ? byId.get(clip.assetId) : undefined) ?? clip.asset
      return {
        id: clip.id,
        type: clip.type,
        track: clip.trackIndex,
        start: round(clip.startTime),
        duration: round(clip.duration),
        end: round(clip.startTime + clip.duration),
        source_in: round(clip.trimStart),
        speed: clip.speed,
        asset_id: clip.assetId,
        name: clip.type === 'text' ? (clip.textStyle?.text ?? 'Text') : assetName(asset),
        linked_clip_ids: clip.linkedClipIds ?? [],
      }
    }),
    subtitles: timeline.subtitles.length,
  }
}

export function describeAssets(assets: Asset[]): Record<string, unknown>[] {
  return assets.map((asset) => ({
    id: asset.id,
    type: asset.type,
    name: assetName(asset),
    path: asset.path,
    duration: asset.duration ?? null,
    width: asset.width ?? null,
    height: asset.height ?? null,
  }))
}

export function describeEditorState(state: EditorState): Record<string, unknown> {
  const model = state.editorModel
  return {
    active_timeline_id: model.activeTimelineId,
    timelines: model.timelines.map((timeline) =>
      describeTimeline(timeline, model.assets, timeline.id === model.activeTimelineId),
    ),
    assets: describeAssets(model.assets),
  }
}

// ---- lookups --------------------------------------------------------------------------------

/** Make ``timelineId`` the active timeline (edits apply to the active one). */
export function withTimeline(state: EditorState, timelineId: string | undefined): EditorState {
  if (!timelineId || timelineId === state.editorModel.activeTimelineId) return state
  if (!state.editorModel.timelines.some((timeline) => timeline.id === timelineId)) {
    throw new EditorBridgeError(`No timeline '${timelineId}' in this project.`)
  }
  return switchActiveTimeline(state, timelineId)
}

function activeTimeline(state: EditorState): Timeline {
  const timeline = selectActiveTimeline(state)
  if (!timeline) throw new EditorBridgeError('This project has no timeline.')
  return timeline
}

function findClip(timeline: Timeline, clipId: string): TimelineClip {
  const clip = timeline.clips.find((candidate) => candidate.id === clipId)
  if (!clip) throw new EditorBridgeError(`No clip '${clipId}' on timeline '${timeline.name}'. Call get_project for clip ids.`)
  return clip
}

function trackAt(timeline: Timeline, index: number): Track {
  const track = timeline.tracks[index]
  if (!track || !Number.isInteger(index)) {
    throw new EditorBridgeError(`No track ${index}; this timeline has tracks 0-${timeline.tracks.length - 1}.`)
  }
  return track
}

function requireUnlocked(timeline: Timeline, clip: TimelineClip): void {
  const track = trackAt(timeline, clip.trackIndex)
  if (track.locked) throw new EditorBridgeError(`Track ${track.name} is locked. Unlock it in the editor first.`)
}

function withLinked(timeline: Timeline, clip: TimelineClip): TimelineClip[] {
  const linked = (clip.linkedClipIds ?? [])
    .map((id) => timeline.clips.find((candidate) => candidate.id === id))
    .filter((candidate): candidate is TimelineClip => candidate != null)
  return [clip, ...linked]
}

function sourceDuration(state: EditorState, clip: TimelineClip): number | null {
  if (clip.type !== 'video' && clip.type !== 'audio') return null
  const asset = selectAssets(state).find((candidate) => candidate.id === clip.assetId) ?? clip.asset
  return asset?.duration ?? null
}

function mapActiveClips(state: EditorState, mapper: (clips: TimelineClip[]) => TimelineClip[]): EditorState {
  const timelineId = state.editorModel.activeTimelineId
  return {
    ...state,
    editorModel: {
      ...state.editorModel,
      timelines: state.editorModel.timelines.map((timeline) =>
        timeline.id === timelineId ? { ...timeline, clips: mapper(timeline.clips) } : timeline,
      ),
    },
    projectSync: { ...state.projectSync, dirty: true },
  }
}

function newClipIds(before: Timeline, after: EditorState): string[] {
  const known = new Set(before.clips.map((clip) => clip.id))
  return activeTimeline(after).clips.filter((clip) => !known.has(clip.id)).map((clip) => clip.id)
}

// ---- edits ----------------------------------------------------------------------------------

export interface EditResult {
  state: EditorState
  result: Record<string, unknown>
}

/** Put an asset on a track at ``start_time``, or after the track's last clip. Overlapped clips are cut. */
export function placeClip(state: EditorState, args: ArgReader): EditResult {
  const assetId = args.string('asset_id')
  const asset = selectAssets(state).find((candidate) => candidate.id === assetId)
  if (!asset) throw new EditorBridgeError(`No asset '${assetId}' in this project. Add it with add_media first.`)
  const timeline = activeTimeline(state)
  const trackIndex = args.optionalNumber('track_index') ?? (asset.type === 'audio' ? audioTrackIndex(timeline) : 0)
  const track = trackAt(timeline, trackIndex)
  const wantsAudio = asset.type === 'audio'
  if ((track.kind ?? 'video') === 'audio' && !wantsAudio) {
    throw new EditorBridgeError(`Track ${track.name} is an audio track; put ${asset.type} clips on a video track.`)
  }
  if (wantsAudio && (track.kind ?? 'video') !== 'audio') {
    throw new EditorBridgeError(`Track ${track.name} is a video track; put audio clips on an audio track.`)
  }
  if (track.locked) throw new EditorBridgeError(`Track ${track.name} is locked. Unlock it in the editor first.`)
  const startTime = args.optionalNumber('start_time')
  if (startTime !== undefined && startTime < 0) throw new EditorBridgeError("'start_time' cannot be negative.")

  // The editor drops picture only onto source-patched tracks (V1 by default). The agent named this
  // track, so patch it for this placement and put the user's patch setting back afterwards.
  const patched = setTrackPatched(state, trackIndex, true)
  const inserted = insertAssetsToTimeline(patched, { assets: [asset], trackIndex, startTime })
  const next = setTrackPatched(inserted, trackIndex, track.sourcePatched)
  const clipIds = newClipIds(timeline, next)
  if (clipIds.length === 0) throw new EditorBridgeError(`Could not place '${assetId}' on track ${track.name}.`)
  return { state: next, result: { clip_ids: clipIds } }
}

function setTrackPatched(state: EditorState, trackIndex: number, value: boolean | undefined): EditorState {
  const timelineId = state.editorModel.activeTimelineId
  return {
    ...state,
    editorModel: {
      ...state.editorModel,
      timelines: state.editorModel.timelines.map((timeline) =>
        timeline.id === timelineId
          ? {
              ...timeline,
              tracks: timeline.tracks.map((track, index) => {
                if (index !== trackIndex) return track
                const { sourcePatched: _previous, ...rest } = track
                return value === undefined ? rest : { ...rest, sourcePatched: value }
              }),
            }
          : timeline,
      ),
    },
  }
}

function audioTrackIndex(timeline: Timeline): number {
  const index = timeline.tracks.findIndex((track) => track.kind === 'audio' && track.type !== 'subtitle')
  if (index < 0) throw new EditorBridgeError('This timeline has no audio track.')
  return index
}

/** Move a clip (and the clips linked to it) to ``start_time`` and/or another track. */
export function moveClip(state: EditorState, args: ArgReader): EditResult {
  const timeline = activeTimeline(state)
  const clip = findClip(timeline, args.string('clip_id'))
  requireUnlocked(timeline, clip)
  const startTime = args.optionalNumber('start_time') ?? clip.startTime
  if (startTime < 0) throw new EditorBridgeError("'start_time' cannot be negative.")
  const targetTrack = args.optionalNumber('track_index')
  if (targetTrack !== undefined) {
    const track = trackAt(timeline, targetTrack)
    const clipIsAudio = clip.type === 'audio'
    if ((track.kind ?? 'video') === 'audio' !== clipIsAudio || track.type === 'subtitle') {
      throw new EditorBridgeError(`A ${clip.type} clip cannot go on track ${track.name}.`)
    }
    if (track.locked) throw new EditorBridgeError(`Track ${track.name} is locked. Unlock it in the editor first.`)
  }
  const delta = startTime - clip.startTime
  const moved = withLinked(timeline, clip)
  const movedIds = new Set(moved.map((candidate) => candidate.id))
  const next = mapActiveClips(state, (clips) =>
    resolveOverlaps(
      clips.map((candidate) => {
        if (!movedIds.has(candidate.id)) return candidate
        return {
          ...candidate,
          startTime: Math.max(0, candidate.startTime + delta),
          trackIndex: candidate.id === clip.id && targetTrack !== undefined ? targetTrack : candidate.trackIndex,
        }
      }),
      movedIds,
    ),
  )
  return { state: next, result: { moved_clip_ids: [...movedIds] } }
}

/**
 * Set which part of the source a clip shows: ``source_in`` (seconds into the media) and ``duration``
 * (seconds on the timeline). Linked clips follow. A clip cannot run past the end of its media.
 */
export function trimClip(state: EditorState, args: ArgReader): EditResult {
  const timeline = activeTimeline(state)
  const clip = findClip(timeline, args.string('clip_id'))
  requireUnlocked(timeline, clip)
  const sourceIn = args.optionalNumber('source_in') ?? clip.trimStart
  const duration = args.optionalNumber('duration') ?? clip.duration
  if (sourceIn < 0) throw new EditorBridgeError("'source_in' cannot be negative.")
  if (duration < MIN_CLIP_SECONDS) throw new EditorBridgeError(`'duration' must be at least ${MIN_CLIP_SECONDS} s.`)

  const media = sourceDuration(state, clip)
  let trimEnd = clip.trimEnd
  if (media !== null) {
    const used = sourceIn + duration * clip.speed
    if (used > media + EPSILON) {
      const room = Math.max(0, (media - sourceIn) / clip.speed)
      throw new EditorBridgeError(
        `The media is ${round(media)} s long, so from source_in ${round(sourceIn)} s the clip can be at most ${round(room)} s.`,
      )
    }
    trimEnd = Math.max(0, media - used)
  } else if (args.optionalNumber('source_in') !== undefined) {
    throw new EditorBridgeError(`A ${clip.type} clip has no source to trim; set only 'duration'.`)
  }

  const changed = withLinked(timeline, clip)
  const changedIds = new Set(changed.map((candidate) => candidate.id))
  const next = mapActiveClips(state, (clips) =>
    resolveOverlaps(
      clips.map((candidate) =>
        changedIds.has(candidate.id)
          ? { ...candidate, trimStart: media !== null ? sourceIn : candidate.trimStart, duration, trimEnd: media !== null ? trimEnd : candidate.trimEnd }
          : candidate,
      ),
      changedIds,
    ),
  )
  return { state: next, result: { clip_ids: [...changedIds] } }
}

/** Cut a clip (and its linked clips) in two at ``time`` (seconds on the timeline). */
export function splitClip(state: EditorState, args: ArgReader): EditResult {
  const timeline = activeTimeline(state)
  const clip = findClip(timeline, args.string('clip_id'))
  requireUnlocked(timeline, clip)
  const time = args.number('time')
  const offset = time - clip.startTime
  if (offset <= MIN_CLIP_SECONDS || offset >= clip.duration - MIN_CLIP_SECONDS) {
    throw new EditorBridgeError(
      `'time' must fall inside the clip, between ${round(clip.startTime + MIN_CLIP_SECONDS)} and ${round(clip.startTime + clip.duration - MIN_CLIP_SECONDS)} s.`,
    )
  }
  const next = splitClipsAtTime(state, [clip.id], time)
  return { state: next, result: { new_clip_ids: newClipIds(timeline, next) } }
}

/** Remove clips; their linked clips go too unless ``keep_linked`` is set. */
export function deleteTimelineClips(state: EditorState, args: ArgReader, keepLinked: boolean): EditResult {
  const timeline = activeTimeline(state)
  const ids = new Set<string>()
  for (const clipId of args.stringList('clip_ids')) {
    const clip = findClip(timeline, clipId)
    requireUnlocked(timeline, clip)
    for (const candidate of keepLinked ? [clip] : withLinked(timeline, clip)) ids.add(candidate.id)
  }
  return { state: deleteClips(state, [...ids]), result: { deleted_clip_ids: [...ids] } }
}

/** Undo the last edit (an agent's or the user's). Only the open editor keeps an undo history. */
export function undoLastEdit(state: EditorState): EditResult {
  if (state.history.undoStack.length === 0) throw new EditorBridgeError('There is nothing to undo.')
  return { state: undo(state), result: { undone: true } }
}
