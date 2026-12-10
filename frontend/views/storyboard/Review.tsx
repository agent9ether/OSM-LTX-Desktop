/**
 * OSM: the Review tab of a project. The whole cut as one player, a scene strip, Video / Dialog /
 * Transitions / Status lanes with a playhead, and per-scene review: details and history, each version
 * with a verdict and note (and side-by-side Compare), and comments that can point at a moment.
 */
import { useEffect, useMemo, useRef, useState } from 'react'
import { AlertCircle, Check, CheckCircle2, Circle, Columns2, Film, MessageSquare, Pencil, RefreshCw, Sparkles, Trash2, X } from 'lucide-react'

import { Badge, type BadgeAppearance } from '@/ds/Badge/Badge'
import { Button } from '@/ds/Button/Button'
import { useProjects } from '../../contexts/ProjectContext'
import { pathToFileUrl } from '../../lib/file-url'
import { readProject } from '../../lib/project-storage'
import {
  sceneStatusValues,
  sceneTransitionValues,
  versionVerdictValues,
  type Project,
  type Scene,
  type SceneStatus,
  type SceneTransition,
  type VersionVerdict,
} from '../../types/project-model'
import { mainImage, sceneIngredients } from '../ingredients/ingredients-model'
import { queueSceneGeneration } from './scene-generation'
import { SceneField } from './Storyboard'
import {
  StoryboardError,
  buildStoryboardTimeline,
  currentVersion,
  sceneVersions,
  setCurrentVersion,
  updateScene,
} from './storyboard-model'
import {
  TRANSITION_LABEL,
  VERDICT_LABEL,
  addComment,
  deleteComment,
  openComments,
  sceneRanges,
  setCommentResolved,
  setSceneTransition,
  setVersionVerdict,
  versionNote,
  versionVerdict,
  type SceneRange,
} from './review-model'
import styles from './Review.module.scss'

const STATUS_LABEL: Record<SceneStatus, string> = {
  draft: 'Draft',
  'needs-edit': 'Needs Edit',
  approved: 'Approved',
  regenerate: 'Regenerate',
}
const VERDICT_BADGE: Record<VersionVerdict, BadgeAppearance> = {
  draft: 'neutral',
  'in-review': 'warning',
  approved: 'success',
  rejected: 'danger',
}
type PanelTab = 'details' | 'versions' | 'comments'

function clock(seconds: number): string {
  const total = Math.max(0, seconds)
  const minutes = Math.floor(total / 60)
  const rest = total - minutes * 60
  return `${minutes.toString().padStart(2, '0')}:${rest.toFixed(1).padStart(4, '0')}`
}

function sceneCode(number: number): string {
  return `S${number.toString().padStart(2, '0')}`
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

function StatusIcon({ scene }: { scene: Scene }) {
  if (scene.pendingGenerationId) return <RefreshCw size={14} className={styles.spin} aria-label="Generating" />
  if (scene.lastError) return <AlertCircle size={14} className={styles.iconDanger} aria-label="Last generation failed" />
  if (scene.status === 'approved') return <CheckCircle2 size={14} className={styles.iconOk} aria-label="Approved" />
  if (scene.status === 'needs-edit' || scene.status === 'regenerate') return <Circle size={14} className={styles.iconWarn} aria-label={STATUS_LABEL[scene.status]} />
  return <Circle size={14} className={styles.iconMuted} aria-label="Draft" />
}

function statusChip(scene: Scene): { label: string; tone: string } {
  if (scene.pendingGenerationId) return { label: 'Updating', tone: styles.chipInfo }
  if (scene.lastError) return { label: 'Failed', tone: styles.chipDanger }
  if (scene.status === 'approved') return { label: 'Approved', tone: styles.chipOk }
  if (scene.status === 'needs-edit') return { label: 'Needs Revision', tone: styles.chipDanger }
  if (scene.status === 'regenerate') return { label: 'Regenerate', tone: styles.chipWarn }
  return { label: 'Draft', tone: styles.chipMuted }
}

/** Two versions side by side, played together. */
function CompareVersions({ project, scene, onClose, onUse }: {
  project: Project
  scene: Scene
  onClose: () => void
  onUse: (index: number) => void
}) {
  const versions = sceneVersions(project, scene)
  const current = versions.findIndex((version) => version.current)
  const [left, setLeft] = useState(Math.max(0, current - 1))
  const [right, setRight] = useState(Math.max(0, current))
  const leftRef = useRef<HTMLVideoElement>(null)
  const rightRef = useRef<HTMLVideoElement>(null)
  const both = (action: (video: HTMLVideoElement) => void) => {
    for (const video of [leftRef.current, rightRef.current]) if (video) action(video)
  }
  const side = (index: number, setIndex: (value: number) => void, ref: React.RefObject<HTMLVideoElement>) => (
    <div className={styles.compareSide}>
      <div className={styles.compareHead}>
        <select className={styles.select} value={index} onChange={(event) => setIndex(Number(event.target.value))} aria-label="Version">
          {versions.map((version) => (
            <option key={version.index} value={version.index}>
              v{version.index + 1}{version.current ? ' (current)' : ''} · {VERDICT_LABEL[versionVerdict(scene, version.take.path)]}
            </option>
          ))}
        </select>
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Use this" disabled={versions[index]?.current} onClick={() => onUse(index)} />
      </div>
      {versions[index] ? <video ref={ref} className={styles.compareVideo} src={pathToFileUrl(versions[index].take.path)} muted={ref === rightRef} /> : null}
      <p className={styles.muted}>{versions[index] ? versionNote(scene, versions[index].take.path) || 'No note.' : ''}</p>
    </div>
  )
  return (
    <div className={styles.overlay} role="dialog" aria-label="Compare versions">
      <div className={styles.compare}>
        <div className={styles.compareTitle}>
          <h3>Compare versions · {scene.title}</h3>
          <button type="button" className={styles.iconButton} aria-label="Close" onClick={onClose}><X size={18} /></button>
        </div>
        <div className={styles.compareRow}>
          {side(left, setLeft, leftRef)}
          {side(right, setRight, rightRef)}
        </div>
        <div className={styles.compareControls}>
          <Button appearance="neutral" hierarchy="primary" size="md" label="Play both" onClick={() => both((video) => { video.currentTime = 0; void video.play() })} />
          <Button appearance="neutral" hierarchy="secondary" size="md" label="Pause" onClick={() => both((video) => video.pause())} />
          <span className={styles.muted}>The right side is muted so the sound does not double.</span>
        </div>
      </div>
    </div>
  )
}

export function Review({ project }: { project: Project }) {
  const { setProject, setCurrentTab } = useProjects()
  const ranges = useMemo(() => sceneRanges(project), [project])
  const total = ranges.at(-1)?.end ?? 0
  const [selectedId, setSelectedId] = useState<string | null>(project.scenes[0]?.id ?? null)
  const [tab, setTab] = useState<PanelTab>('details')
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [message, setMessage] = useState<string | null>(null)
  const [comparing, setComparing] = useState(false)
  const [commentDraft, setCommentDraft] = useState('')
  const [pinToTime, setPinToTime] = useState(true)
  const [historyOpen, setHistoryOpen] = useState(false)
  const videoRef = useRef<HTMLVideoElement>(null)
  const pendingSeek = useRef<number | null>(null)

  const selectedRange: SceneRange | undefined = ranges.find((range) => range.scene.id === selectedId) ?? ranges[0]
  const selected = selectedRange?.scene
  const take = selected ? currentVersion(project, selected) : null

  const edit = (change: (latest: Project) => Project) => {
    try {
      setProject(project.id, change(readProject(project.id) ?? project))
      setMessage(null)
    } catch (error) {
      setMessage(errorText(error))
    }
  }

  /** Show the scene playing at ``seconds`` into the cut, at the right point of its version. */
  const seek = (seconds: number) => {
    const range = ranges.find((candidate) => seconds < candidate.end) ?? ranges.at(-1)
    if (!range) return
    const offset = Math.max(0, seconds - range.start)
    if (range.scene.id !== selectedRange?.scene.id) {
      pendingSeek.current = offset
      setSelectedId(range.scene.id)
    } else if (videoRef.current) {
      videoRef.current.currentTime = offset
    }
    setTime(range.start + offset)
  }

  useEffect(() => {
    const video = videoRef.current
    if (!video) return
    const offset = pendingSeek.current ?? 0
    pendingSeek.current = null
    video.currentTime = offset
    if (playing) void video.play().catch(() => setPlaying(false))
  }, [take?.path]) // eslint-disable-line react-hooks/exhaustive-deps

  const onTimeUpdate = () => {
    const video = videoRef.current
    if (video && selectedRange) setTime(selectedRange.start + video.currentTime)
  }
  const onEnded = () => {
    const index = ranges.findIndex((range) => range.scene.id === selectedRange?.scene.id)
    const next = ranges.slice(index + 1).find((range) => currentVersion(project, range.scene))
    if (playing && next) {
      setSelectedId(next.scene.id)
      setTime(next.start)
    } else {
      setPlaying(false)
    }
  }
  const togglePlay = () => {
    const video = videoRef.current
    if (!video) return
    if (video.paused) {
      setPlaying(true)
      void video.play().catch(() => setPlaying(false))
    } else {
      setPlaying(false)
      video.pause()
    }
  }

  const regenerate = async () => {
    if (!selected) return
    try {
      await queueSceneGeneration({ setProject }, project.id, selected.id)
      setMessage(null)
    } catch (error) {
      setMessage(errorText(error))
    }
  }
  const openInTimeline = () => {
    try {
      const built = buildStoryboardTimeline(readProject(project.id) ?? project)
      setProject(project.id, built.project)
      setCurrentTab('video-editor')
    } catch (error) {
      setMessage(error instanceof StoryboardError ? error.message : errorText(error))
    }
  }
  const postComment = () => {
    if (!selected || !commentDraft.trim()) return
    const at = pinToTime && selectedRange ? Math.max(0, time - selectedRange.start) : null
    edit((latest) => addComment(latest, selected.id, commentDraft, { at }).project)
    setCommentDraft('')
  }

  if (project.scenes.length === 0) {
    return (
      <div className={styles.empty}>
        <Film className={styles.emptyIcon} />
        <h2>Nothing to review yet</h2>
        <p>Add and generate scenes in the Storyboard tab, then review the cut here.</p>
        <Button appearance="brand" hierarchy="primary" size="md" label="Go to Storyboard" onClick={() => setCurrentTab('storyboard')} />
      </div>
    )
  }

  const versions = selected ? sceneVersions(project, selected) : []
  const pxPerSecond = total > 0 ? 100 / total : 0
  const history = selected ? [...selected.events].reverse() : []

  return (
    <div className={styles.root}>
      <aside className={styles.strip} aria-label="Scene strip">
        <div className={styles.stripHead}>Scene Strip ({project.scenes.length} clips)</div>
        {ranges.map((range) => {
          const thumb = currentVersion(project, range.scene)
          const open = openComments(range.scene)
          return (
            <button key={range.scene.id} type="button" data-testid="review-scene"
              className={range.scene.id === selected?.id ? styles.stripItemOn : styles.stripItem}
              onClick={() => { setPlaying(false); seek(range.start) }}>
              <span className={styles.stripThumb}>
                {thumb?.smallThumbnailPath ? <img src={pathToFileUrl(thumb.smallThumbnailPath)} alt="" /> : null}
                <span className={styles.stripCode}>{sceneCode(range.number)}</span>
              </span>
              <span className={styles.stripText}>
                <span className={styles.stripTitle}>{range.number.toString().padStart(2, '0')} {range.scene.title}<StatusIcon scene={range.scene} /></span>
                <span className={styles.muted}>{clock(range.start)} – {clock(range.end)} ({(range.end - range.start).toFixed(1)}s)</span>
                <span className={styles.stripPrompt}>{range.scene.prompt || 'No prompt yet.'}</span>
                {open ? <span className={styles.commentCount}><MessageSquare size={11} /> {open} open</span> : null}
              </span>
            </button>
          )
        })}
      </aside>

      <section className={styles.center}>
        <div className={styles.player}>
          {take ? (
            <video ref={videoRef} className={styles.video} src={pathToFileUrl(take.path)} onTimeUpdate={onTimeUpdate} onEnded={onEnded}
              onPause={() => { if (videoRef.current?.ended !== true) setPlaying(false) }} onClick={togglePlay} />
          ) : (
            <div className={styles.noVideo}>{selected?.pendingGenerationId ? 'Generating this scene…' : 'No version yet. Generate this scene.'}</div>
          )}
          <div className={styles.playerTag}>
            <strong>{project.name}</strong>
            <span>{selected ? `${sceneCode(selectedRange.number)} · ${selected.title} · ${versions.find((v) => v.current) ? `v${(versions.findIndex((v) => v.current)) + 1} (Current)` : 'no version'}` : ''}</span>
          </div>
          <div className={styles.playerBar}>
            <button type="button" className={styles.playButton} onClick={togglePlay} disabled={!take}>{playing ? 'Pause' : 'Play'}</button>
            <span>{clock(time)} / {clock(total)}</span>
            <input className={styles.scrub} type="range" min={0} max={Math.max(total, 0.1)} step={0.05} value={Math.min(time, total)}
              onChange={(event) => { setPlaying(false); videoRef.current?.pause(); seek(Number(event.target.value)) }} aria-label="Position in the cut" />
          </div>
        </div>

        <div className={styles.actions}>
          <Button appearance="neutral" hierarchy="secondary" size="sm" label="Edit Prompt" leftIcon={<Pencil size={14} />} onClick={() => setTab('details')} />
          <Button appearance="neutral" hierarchy="secondary" size="sm" label={selected?.pendingGenerationId ? 'Generating…' : 'Re-generate'} leftIcon={<Sparkles size={14} />}
            disabled={!selected || selected.pendingGenerationId !== null || !selected.prompt.trim()} onClick={() => void regenerate()} />
          <Button appearance="neutral" hierarchy="secondary" size="sm" label="Compare Versions" leftIcon={<Columns2 size={14} />}
            disabled={versions.length < 2} onClick={() => setComparing(true)} />
          <Button appearance="neutral" hierarchy="secondary" size="sm" label="Open in Timeline" leftIcon={<Film size={14} />} onClick={openInTimeline} />
          <label className={styles.fadeOut}>
            <input type="checkbox" checked={project.storyboard.fadeOut}
              onChange={(event) => edit((latest) => ({ ...latest, storyboard: { ...latest.storyboard, fadeOut: event.target.checked } }))} />
            Fade out at the end
          </label>
        </div>
        {message ? <p className={styles.message}>{message}</p> : null}

        <div className={styles.lanes} aria-label="Review lanes">
          <div className={styles.ruler}>
            {Array.from({ length: 11 }, (_, step) => (
              <span key={step} style={{ left: `${step * 10}%` }}>{clock((total * step) / 10)}</span>
            ))}
          </div>
          <div className={styles.playhead} style={{ left: `calc(var(--lane-label) + (100% - var(--lane-label)) * ${total > 0 ? time / total : 0})` }} />
          {([
            ['Video', (range: SceneRange) => {
              const thumb = currentVersion(project, range.scene)
              return (
                <>
                  {thumb?.smallThumbnailPath ? <img src={pathToFileUrl(thumb.smallThumbnailPath)} alt="" /> : null}
                  <span className={styles.blockLabel}>{sceneCode(range.number)} · {(range.end - range.start).toFixed(1)}s</span>
                </>
              )
            }],
            ['Dialog', (range: SceneRange) => range.scene.dialog.trim()
              ? <span className={styles.dialog}>{range.scene.dialog.trim()}</span>
              : null],
            ['Transitions', (range: SceneRange) => (
              <select className={styles.transition} value={range.scene.transition} aria-label={`Transition into ${range.scene.title}`}
                onClick={(event) => event.stopPropagation()}
                onChange={(event) => edit((latest) => setSceneTransition(latest, range.scene.id, event.target.value as SceneTransition))}>
                {sceneTransitionValues.map((value) => (
                  <option key={value} value={value}>{range.number === 1 && value.startsWith('fade') ? `${TRANSITION_LABEL[value]} in` : TRANSITION_LABEL[value]}</option>
                ))}
              </select>
            )],
            ['Status', (range: SceneRange) => {
              const chip = statusChip(range.scene)
              return <span className={`${styles.chip} ${chip.tone}`}>{chip.label === 'Approved' ? <Check size={11} /> : null}{chip.label}</span>
            }],
          ] as const).map(([lane, render]) => (
            <div key={lane} className={styles.lane}>
              <span className={styles.laneLabel}>{lane}</span>
              <div className={styles.laneTrack}>
                {ranges.map((range) => (
                  <div key={range.scene.id} role="button" tabIndex={0}
                    className={range.scene.id === selected?.id ? styles.blockOn : styles.block}
                    style={{ left: `${range.start * pxPerSecond}%`, width: `${(range.end - range.start) * pxPerSecond}%` }}
                    onClick={() => { setPlaying(false); seek(range.start) }}
                    onKeyDown={(event) => { if (event.key === 'Enter') seek(range.start) }}>
                    {render(range)}
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {selected && selectedRange ? (
        <aside className={styles.panel} aria-label="Review details">
          <div className={styles.panelHead}>
            {take?.smallThumbnailPath ? <img src={pathToFileUrl(take.smallThumbnailPath)} alt="" /> : <span className={styles.panelThumb} />}
            <div>
              <span className={styles.code}>{sceneCode(selectedRange.number)}</span>
              <h3>{selected.title}</h3>
              <span className={styles.muted}>{clock(selectedRange.start)} – {clock(selectedRange.end)} ({(selectedRange.end - selectedRange.start).toFixed(1)}s)</span>
            </div>
            <select className={styles.select} value={selected.status} aria-label="Scene status"
              onChange={(event) => edit((latest) => updateScene(latest, selected.id, { status: event.target.value as SceneStatus }))}>
              {sceneStatusValues.map((status) => <option key={status} value={status}>{STATUS_LABEL[status]}</option>)}
            </select>
          </div>
          <div className={styles.tabs} role="tablist">
            {([['details', 'Details'], ['versions', `Versions (${versions.length})`], ['comments', `Comments (${selected.comments.length})`]] as const).map(([id, label]) => (
              <button key={id} type="button" role="tab" aria-selected={tab === id} className={tab === id ? styles.tabOn : styles.tab} onClick={() => setTab(id)}>{label}</button>
            ))}
          </div>

          {tab === 'details' ? (
            <div className={styles.panelBody}>
              <SceneField label="Prompt" multiline value={selected.prompt} onSave={(prompt) => edit((latest) => updateScene(latest, selected.id, { prompt }))} />
              <SceneField label="Dialog" multiline value={selected.dialog} onSave={(dialog) => edit((latest) => updateScene(latest, selected.id, { dialog }))} />
              <SceneField label="Shot notes" multiline value={selected.shotNotes} onSave={(shotNotes) => edit((latest) => updateScene(latest, selected.id, { shotNotes }))} />
              <div className={styles.field}>
                <span className={styles.fieldLabel}>Linked ingredients ({selected.ingredientIds.length})</span>
                <div className={styles.ingredients}>
                  {sceneIngredients(project, selected).map((ingredient) => {
                    const image = mainImage(ingredient)
                    return (
                      <span key={ingredient.id} className={styles.ingredient} title={ingredient.promptSnippet}>
                        {image ? <img src={pathToFileUrl(image.smallThumbnailPath ?? image.path)} alt="" /> : <span className={styles.ingredientThumb} />}
                        <span>{ingredient.name}</span>
                      </span>
                    )
                  })}
                  <button type="button" className={styles.linkButton} onClick={() => setCurrentTab('ingredients')}>+ Add in Ingredients</button>
                </div>
              </div>
              <div className={styles.field}>
                <span className={styles.fieldLabel}>Revision history</span>
                {history.length === 0 ? <p className={styles.muted}>Nothing yet.</p> : null}
                {(historyOpen ? history : history.slice(0, 6)).map((event, index) => (
                  <div key={`${event.at}-${index}`} className={styles.event}>
                    <span className={styles.eventDot} />
                    <span>{event.text}</span>
                    <span className={styles.muted}>{new Date(event.at).toLocaleString()}</span>
                  </div>
                ))}
                {history.length > 6 ? (
                  <button type="button" className={styles.linkButton} onClick={() => setHistoryOpen(!historyOpen)}>
                    {historyOpen ? 'Show less' : `View full history (${history.length})`}
                  </button>
                ) : null}
              </div>
            </div>
          ) : null}

          {tab === 'versions' ? (
            <div className={styles.panelBody}>
              {versions.length === 0 ? <p className={styles.muted}>No versions yet.</p> : null}
              {[...versions].reverse().map((version) => {
                const verdict = versionVerdict(selected, version.take.path)
                return (
                  <div key={version.index} className={version.current ? styles.versionOn : styles.version}>
                    <div className={styles.versionHead}>
                      {version.take.smallThumbnailPath ? <img src={pathToFileUrl(version.take.smallThumbnailPath)} alt="" /> : <span className={styles.ingredientThumb} />}
                      <strong>v{version.index + 1}{version.current ? ' (Current)' : ''}</strong>
                      <Badge appearance={VERDICT_BADGE[verdict]} size="xs" text={VERDICT_LABEL[verdict]} />
                      <span className={styles.muted}>{new Date(version.take.createdAt).toLocaleString()}</span>
                    </div>
                    <div className={styles.versionControls}>
                      <select className={styles.select} value={verdict} aria-label={`Verdict for version ${version.index + 1}`}
                        onChange={(event) => edit((latest) => setVersionVerdict(latest, selected.id, version.index, event.target.value as VersionVerdict))}>
                        {versionVerdictValues.map((value) => <option key={value} value={value}>{VERDICT_LABEL[value]}</option>)}
                      </select>
                      {version.current ? null : (
                        <Button appearance="neutral" hierarchy="secondary" size="xs" label="Use"
                          onClick={() => edit((latest) => setCurrentVersion(latest, selected.id, version.index))} />
                      )}
                    </div>
                    <SceneField label="Note" value={versionNote(selected, version.take.path)} placeholder="Adjusted color and extended to 12 s."
                      onSave={(note) => edit((latest) => setVersionVerdict(latest, selected.id, version.index, verdict, note))} />
                  </div>
                )
              })}
            </div>
          ) : null}

          {tab === 'comments' ? (
            <div className={styles.panelBody}>
              {selected.comments.length === 0 ? <p className={styles.muted}>No comments yet.</p> : null}
              {selected.comments.map((comment) => (
                <div key={comment.id} className={comment.resolved ? styles.commentResolved : styles.comment}>
                  <div className={styles.commentHead}>
                    <strong>{comment.author}</strong>
                    {comment.at !== null ? (
                      <button type="button" className={styles.linkButton} onClick={() => { setPlaying(false); seek(selectedRange.start + (comment.at ?? 0)) }}>at {clock(comment.at)}</button>
                    ) : null}
                    <span className={styles.muted}>{new Date(comment.createdAt).toLocaleString()}</span>
                  </div>
                  <p>{comment.text}</p>
                  <div className={styles.commentActions}>
                    <button type="button" className={styles.linkButton} onClick={() => edit((latest) => setCommentResolved(latest, selected.id, comment.id, !comment.resolved))}>
                      {comment.resolved ? 'Reopen' : 'Resolve'}
                    </button>
                    <button type="button" className={styles.iconButton} aria-label="Delete comment"
                      onClick={() => { if (window.confirm('Delete this comment?')) edit((latest) => deleteComment(latest, selected.id, comment.id)) }}>
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              ))}
              <textarea className={styles.textarea} rows={3} value={commentDraft} placeholder="Add a comment for this scene…"
                onChange={(event) => setCommentDraft(event.target.value)}
                onKeyDown={(event) => { if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) postComment() }} />
              <div className={styles.commentPost}>
                <label><input type="checkbox" checked={pinToTime} onChange={(event) => setPinToTime(event.target.checked)} /> At {clock(Math.max(0, time - selectedRange.start))}</label>
                <Button appearance="brand" hierarchy="primary" size="sm" label="Comment" disabled={!commentDraft.trim()} onClick={postComment} />
              </div>
            </div>
          ) : null}
        </aside>
      ) : null}

      {comparing && selected ? (
        <CompareVersions project={project} scene={selected} onClose={() => setComparing(false)}
          onUse={(index) => edit((latest) => setCurrentVersion(latest, selected.id, index))} />
      ) : null}
    </div>
  )
}
