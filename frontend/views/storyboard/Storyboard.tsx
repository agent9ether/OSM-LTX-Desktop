/**
 * OSM: the Storyboard tab of a project. Scenes in order, each with a prompt, dialog, shot notes, a
 * review status and generated versions; a preview player that plays one scene or the whole project;
 * and Open in Timeline, which lays the current versions out as a new timeline.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChevronLeft, ChevronRight, Copy, Film, ImagePlus, LayoutGrid, List, MoreHorizontal, Play, Plus, RefreshCw, Sparkles, Trash2, Upload } from 'lucide-react'
import { addEpisode, addSceneToEpisode, deleteEpisode, episodeScenes, moveEpisode, renameEpisode, sceneNumber, setSceneEpisode, type EpisodeFilter } from './episodes-model'

import { Badge, type BadgeAppearance } from '@/ds/Badge/Badge'
import { Button } from '@/ds/Button/Button'
import { useProjects } from '../../contexts/ProjectContext'
import { pathToFileUrl } from '../../lib/file-url'
import { readProject } from '../../lib/project-storage'
import {
  sceneDurationValues,
  sceneStatusValues,
  type Project,
  type Scene,
  type SceneStatus,
} from '../../types/project-model'
import { queueSceneGeneration } from './scene-generation'
import { VideoModelSelect } from './VideoModelSelect'
import { addVisualAssetToProject } from '../../lib/asset-copy'
import { IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, importScenes, uploadSceneVersion, uploadStartImage, type ProjectChange, type UploadDeps } from './storyboard-upload'
import { sceneVideoModel } from './storyboard-video'
import { queueSceneCharacterSwap, swappableCharacters } from './scene-swap'
import {
  INGREDIENT_TYPE_LABEL,
  linkIngredient,
  mainImage,
  sceneIngredients,
  setStartFrame,
  unlinkIngredient,
} from '../ingredients/ingredients-model'
import {
  StoryboardError,
  buildStoryboardTimeline,
  createScene,
  currentVersion,
  sceneGenerationMode,
  deleteScene,
  duplicateScene,
  moveScene,
  sceneStartImage,
  sceneVersions,
  setCurrentVersion,
  updateScene,
  type SceneEdit,
} from './storyboard-model'
import styles from './Storyboard.module.scss'

/** Seconds of a video file, read by the browser. */
function videoSeconds(path: string): Promise<number> {
  return new Promise((resolve, reject) => {
    const video = document.createElement('video')
    const timer = setTimeout(() => reject(new Error(`Timed out reading the length of '${path}'.`)), 15000)
    video.preload = 'metadata'
    video.onloadedmetadata = () => {
      clearTimeout(timer)
      if (Number.isFinite(video.duration) && video.duration > 0) resolve(video.duration)
      else reject(new Error(`Could not read the length of '${path}'.`))
    }
    video.onerror = () => { clearTimeout(timer); reject(new Error(`Could not open '${path}' as a video.`)) }
    video.src = pathToFileUrl(path)
  })
}

function uploadDeps(projectId: string): UploadDeps {
  return { copy: (path, kind) => addVisualAssetToProject(path, projectId, kind), duration: videoSeconds }
}

async function pickFiles(kind: 'video' | 'image', multiple: boolean): Promise<string[]> {
  const paths = await window.electronAPI.showOpenFileDialog({
    title: kind === 'video' ? (multiple ? 'Import videos as scenes' : 'Upload a video') : 'Upload a start image',
    filters: [kind === 'video' ? { name: 'Videos', extensions: [...VIDEO_EXTENSIONS] } : { name: 'Images', extensions: [...IMAGE_EXTENSIONS] }],
    properties: multiple ? ['openFile', 'multiSelections'] : ['openFile'],
  })
  return paths ?? []
}

const STATUS_LABEL: Record<SceneStatus, string> = {
  draft: 'Draft',
  'needs-edit': 'Needs Edit',
  approved: 'Approved',
  regenerate: 'Regenerate',
}
const STATUS_BADGE: Record<SceneStatus, BadgeAppearance> = {
  draft: 'neutral',
  'needs-edit': 'warning',
  approved: 'success',
  regenerate: 'brandSecondary',
}
const RESOLUTION_OPTIONS = ['360p', '540p', '720p', '1080p']
const ASPECT_OPTIONS = ['16:9', '21:9', '4:3', '1:1', '9:16']

function formatTime(seconds: number): string {
  const total = Math.max(0, Math.round(seconds))
  return `${Math.floor(total / 60).toString().padStart(2, '0')}:${(total % 60).toString().padStart(2, '0')}`
}

function errorText(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** A text field that saves when it loses focus, so typing does not rewrite the project per key. */
export function SceneField({
  label,
  value,
  multiline = false,
  placeholder,
  onSave,
}: {
  label: string
  value: string
  multiline?: boolean
  placeholder?: string
  onSave: (value: string) => void
}) {
  const [draft, setDraft] = useState(value)
  useEffect(() => setDraft(value), [value])
  const commit = () => {
    if (draft !== value) onSave(draft)
  }
  return (
    <label className={styles.field}>
      <span className={styles.fieldLabel}>{label}</span>
      {multiline ? (
        <textarea
          className={styles.textarea}
          value={draft}
          placeholder={placeholder}
          rows={label === 'Prompt' ? 5 : 3}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commit}
        />
      ) : (
        <input
          className={styles.input}
          value={draft}
          placeholder={placeholder}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commit}
          onKeyDown={(event) => {
            if (event.key === 'Enter') (event.target as HTMLInputElement).blur()
          }}
        />
      )}
    </label>
  )
}

export function Storyboard({ project }: { project: Project }) {
  const { setProject, setCurrentTab } = useProjects()
  const [selectedId, setSelectedId] = useState<string | null>(project.scenes[0]?.id ?? null)
  const [statusFilter, setStatusFilter] = useState<SceneStatus | 'all'>('all')
  const [layout, setLayout] = useState<'grid' | 'list'>('grid')
  const [menuSceneId, setMenuSceneId] = useState<string | null>(null)
  const [message, setMessage] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [playlist, setPlaylist] = useState<string[] | null>(null)
  const videoRef = useRef<HTMLVideoElement>(null)
  // OSM: which episode's scenes are shown; numbers, play, generate, import and the cut follow it.
  const [episodeFilter, setEpisodeFilter] = useState<EpisodeFilter>('all')
  const episode = project.episodes.find((candidate) => candidate.id === episodeFilter) ?? null
  const filter: EpisodeFilter = episode || episodeFilter === 'none' ? episodeFilter : 'all'
  // The episode new scenes go into: the one shown, or (showing all) the selected scene's.
  const targetEpisodeId = (selectedScene: Scene | undefined) =>
    episode ? episode.id : filter === 'none' ? null : selectedScene?.episodeId ?? null

  const scenes = useMemo(() => episodeScenes(project, filter).map(({ scene }) => scene), [project, filter])
  const selectedIndex = Math.max(0, scenes.findIndex((scene) => scene.id === selectedId))
  const selected: Scene | undefined = scenes[selectedIndex]
  const totalSeconds = scenes.reduce((sum, scene) => sum + scene.duration, 0)
  const visible = statusFilter === 'all' ? scenes : scenes.filter((scene) => scene.status === statusFilter)

  useEffect(() => {
    if (!selected && scenes[0]) setSelectedId(scenes[0].id)
  }, [scenes, selected])

  /** Apply ``change`` to the newest saved copy of the project. */
  const edit = useCallback((change: (latest: Project) => Project) => {
    try {
      const latest = readProject(project.id) ?? project
      setProject(project.id, change(latest))
      setMessage(null)
    } catch (error) {
      setMessage(errorText(error))
    }
  }, [project, setProject])

  // OSM: copy the picked files in, then change the latest project once; a failed copy changes nothing.
  const upload = useCallback(async (kind: 'video' | 'image', multiple: boolean, make: (paths: string[], deps: UploadDeps) => Promise<ProjectChange>) => {
    const paths = await pickFiles(kind, multiple)
    if (!paths.length) return
    setBusy(true)
    setMessage(null)
    try {
      const change = await make(paths, uploadDeps(project.id))
      edit(change)
    } catch (error) {
      setMessage(errorText(error))
    } finally {
      setBusy(false)
    }
  }, [edit, project.id])

  const editScene = (sceneId: string, sceneEdit: SceneEdit) => edit((latest) => updateScene(latest, sceneId, sceneEdit))

  const addNewScene = () => {
    const scene = createScene({ title: `Scene ${sceneNumber(scenes.length)}`, act: selected?.act ?? '' })
    const episodeId = targetEpisodeId(selected)
    edit((latest) => addSceneToEpisode(latest, scene, episodeId, selected && selected.episodeId === episodeId ? selected.id : null))
    setSelectedId(scene.id)
  }

  const generate = async (sceneIds: string[]) => {
    setBusy(true)
    setMessage(null)
    const failures: string[] = []
    for (const sceneId of sceneIds) {
      try {
        await queueSceneGeneration({ setProject }, project.id, sceneId)
      } catch (error) {
        failures.push(errorText(error))
      }
    }
    setBusy(false)
    if (failures.length) setMessage(failures.join(' '))
  }

  // OSM: Character Swap of the scene's current version (scene-swap.ts).
  const swapCharacter = async (sceneId: string, ingredientId: string) => {
    setBusy(true)
    setMessage(null)
    try {
      await queueSceneCharacterSwap({ setProject }, project.id, sceneId, ingredientId)
    } catch (error) {
      setMessage(errorText(error))
    }
    setBusy(false)
  }

  const openInTimeline = () => {
    try {
      const latest = readProject(project.id) ?? project
      const built = buildStoryboardTimeline(latest, episode?.id ?? null)
      setProject(project.id, built.project)
      setCurrentTab('video-editor')
      if (built.skipped.length) setMessage(`Skipped scenes without a version: ${built.skipped.join(', ')}.`)
    } catch (error) {
      setMessage(error instanceof StoryboardError ? error.message : errorText(error))
    }
  }

  // ---- preview player ---------------------------------------------------------------------
  const selectedTake = selected ? currentVersion(project, selected) : null
  const playingSceneId = playlist?.[0] ?? null
  const playingScene = playingSceneId ? scenes.find((scene) => scene.id === playingSceneId) : undefined
  const previewScene = playingScene ?? selected
  const previewTake = previewScene ? currentVersion(project, previewScene) : null
  const previewStart = previewScene && !previewTake ? sceneStartImage(project, previewScene) : null

  useEffect(() => {
    const video = videoRef.current
    if (!video || !playlist) return
    video.currentTime = 0
    void video.play().catch(() => undefined)
  }, [playlist])

  const playScene = () => {
    if (selected && selectedTake) setPlaylist([selected.id])
  }
  const playProject = () => {
    const withVersions = scenes.filter((scene) => currentVersion(project, scene))
    if (withVersions.length) setPlaylist(withVersions.map((scene) => scene.id))
    else setMessage('No scene has a generated version yet.')
  }
  const onEnded = () => {
    setPlaylist((current) => {
      const rest = current ? current.slice(1) : []
      if (rest[0]) setSelectedId(rest[0])
      return rest.length ? rest : null
    })
  }

  const step = (delta: number) => {
    const next = scenes[selectedIndex + delta]
    if (next) {
      setPlaylist(null)
      setSelectedId(next.id)
    }
  }

  const acts = useMemo(() => {
    const groups: { act: string; scenes: { scene: Scene; index: number }[] }[] = []
    scenes.forEach((scene, index) => {
      const last = groups[groups.length - 1]
      if (last && last.act === scene.act) last.scenes.push({ scene, index })
      else groups.push({ act: scene.act, scenes: [{ scene, index }] })
    })
    return groups
  }, [scenes])

  const missing = scenes.filter((scene) => !scene.assetId && !scene.pendingGenerationId && scene.prompt.trim())

  // Moves within the scenes shown: next to the neighbour shown, wherever it is in the whole storyboard.
  const moveNextTo = (sceneId: string, neighbour: Scene | undefined) => {
    if (!neighbour) return
    edit((latest) => moveScene(latest, sceneId, latest.scenes.findIndex((candidate) => candidate.id === neighbour.id)))
  }

  const newEpisode = () => {
    let created: string | null = null
    edit((latest) => {
      const added = addEpisode(latest)
      created = added.episodeId
      return added.project
    })
    if (created) setEpisodeFilter(created)
  }
  const unassigned = project.scenes.filter((scene) => scene.episodeId === null).length
  const episodeIndex = episode ? project.episodes.indexOf(episode) : -1

  if (project.scenes.length === 0 && project.episodes.length === 0) {
    return (
      <div className={styles.empty}>
        <Film className={styles.emptyIcon} />
        <h2 className={styles.emptyTitle}>Plan your film scene by scene</h2>
        <p className={styles.emptyText}>
          Each scene has a prompt, dialog and shot notes. Generate versions, mark them approved, then open the
          storyboard as a timeline.
        </p>
        <Button appearance="brand" hierarchy="primary" size="md" label="Add first scene" leftIcon={<Plus size={16} />} onClick={addNewScene} />
      </div>
    )
  }

  const versions = selected ? sceneVersions(project, selected) : []

  return (
    <div className={styles.root}>
      <div className={styles.main}>
        <section className={styles.top}>
          <div className={styles.player}>
            {previewTake ? (
              <video
                ref={videoRef}
                key={previewTake.path}
                className={styles.video}
                src={pathToFileUrl(previewTake.path)}
                poster={previewTake.bigThumbnailPath ? pathToFileUrl(previewTake.bigThumbnailPath) : undefined}
                controls
                autoPlay={playlist !== null}
                onEnded={onEnded}
              />
            ) : previewStart ? (
              // OSM: with no version yet, show the image the scene will start from.
              <div className={styles.startPreview}>
                <img src={pathToFileUrl(previewStart.path)} alt="" />
                <span className={styles.startLabel}>
                  {selected?.pendingGenerationId ? 'Start image · generating…' : 'Start image · no version yet'}
                </span>
              </div>
            ) : (
              <div className={styles.noVideo}>
                {selected?.pendingGenerationId ? 'Generating this scene…' : 'No version yet. Generate this scene.'}
              </div>
            )}
            <div className={styles.playerBar}>
              <button type="button" className={styles.iconButton} aria-label="Previous scene" onClick={() => step(-1)} disabled={selectedIndex === 0}>
                <ChevronLeft size={16} />
              </button>
              <span>Scene {sceneNumber(selectedIndex)} / {scenes.length.toString().padStart(2, '0')}</span>
              <button type="button" className={styles.iconButton} aria-label="Next scene" onClick={() => step(1)} disabled={selectedIndex >= scenes.length - 1}>
                <ChevronRight size={16} />
              </button>
              <span className={styles.spacer} />
              <Badge appearance="overlay" size="sm" text={project.storyboard.resolution} />
              <Badge appearance="overlay" size="sm" text={project.storyboard.aspectRatio} />
            </div>
          </div>
          <div className={styles.sceneSummary}>
            <div className={styles.playButtons}>
              <Button appearance="neutral" hierarchy="secondary" size="md" label="Play Scene" leftIcon={<Play size={14} />} onClick={playScene} disabled={!selectedTake} />
              <Button appearance="neutral" hierarchy="primary" size="md" label={episode ? 'Play Episode' : 'Play Project'} leftIcon={<Play size={14} />} onClick={playProject} />
            </div>
            {selected ? (
              <>
                <h2 className={styles.summaryTitle}>Scene {sceneNumber(selectedIndex)} · {selected.title}</h2>
                <p className={styles.summaryMeta}>{formatTime(selected.duration)} · {STATUS_LABEL[selected.status]}{selected.act ? ` · ${selected.act}` : ''}</p>
                <p className={styles.summaryText}>{selected.prompt || 'No prompt yet.'}</p>
              </>
            ) : null}
          </div>
        </section>

        <section className={styles.sceneArea}>
          <div className={styles.episodes} role="tablist" aria-label="Episodes">
            <button type="button" role="tab" aria-selected={filter === 'all'} className={filter === 'all' ? styles.episodeOn : styles.episodeTab}
              onClick={() => setEpisodeFilter('all')}>All episodes</button>
            {project.episodes.map((item) => (
              <button type="button" role="tab" key={item.id} aria-selected={filter === item.id}
                className={filter === item.id ? styles.episodeOn : styles.episodeTab} onClick={() => setEpisodeFilter(item.id)}>{item.title}</button>
            ))}
            {project.episodes.length > 0 && unassigned > 0 ? (
              <button type="button" role="tab" aria-selected={filter === 'none'} className={filter === 'none' ? styles.episodeOn : styles.episodeTab}
                onClick={() => setEpisodeFilter('none')}>No episode ({unassigned})</button>
            ) : null}
            <Button appearance="neutral" hierarchy="plain" size="sm" label="Episode" leftIcon={<Plus size={14} />} onClick={newEpisode} />
            {episode ? (
              <span className={styles.episodeTools}>
                <SceneField label="Episode title" value={episode.title} onSave={(title) => edit((latest) => renameEpisode(latest, episode.id, title))} />
                <button type="button" className={styles.iconButton} aria-label="Move episode earlier" disabled={episodeIndex <= 0}
                  onClick={() => edit((latest) => moveEpisode(latest, episode.id, episodeIndex - 1))}><ChevronLeft size={16} /></button>
                <button type="button" className={styles.iconButton} aria-label="Move episode later" disabled={episodeIndex >= project.episodes.length - 1}
                  onClick={() => edit((latest) => moveEpisode(latest, episode.id, episodeIndex + 1))}><ChevronRight size={16} /></button>
                <button type="button" className={styles.iconButton} aria-label="Delete episode" onClick={() => {
                  if (window.confirm(`Delete episode "${episode.title}"? Its scenes stay on the storyboard, in no episode.`)) {
                    edit((latest) => deleteEpisode(latest, episode.id))
                    setEpisodeFilter('all')
                  }
                }}><Trash2 size={16} /></button>
              </span>
            ) : null}
          </div>
          <div className={styles.toolbar}>
            <span className={styles.count}>{scenes.length} Scenes · {formatTime(totalSeconds)}</span>
            <span className={styles.spacer} />
            <select className={styles.select} value={statusFilter} onChange={(event) => setStatusFilter(event.target.value as SceneStatus | 'all')} aria-label="Filter by status">
              <option value="all">All Status</option>
              {sceneStatusValues.map((status) => <option key={status} value={status}>{STATUS_LABEL[status]}</option>)}
            </select>
            <select className={styles.select} value={project.storyboard.resolution} aria-label="Resolution"
              onChange={(event) => edit((latest) => ({ ...latest, storyboard: { ...latest.storyboard, resolution: event.target.value } }))}>
              {RESOLUTION_OPTIONS.map((value) => <option key={value} value={value}>{value}</option>)}
            </select>
            <select className={styles.select} value={project.storyboard.aspectRatio} aria-label="Aspect ratio"
              onChange={(event) => edit((latest) => ({ ...latest, storyboard: { ...latest.storyboard, aspectRatio: event.target.value } }))}>
              {ASPECT_OPTIONS.map((value) => <option key={value} value={value}>{value}</option>)}
            </select>
            <VideoModelSelect className={styles.select} ariaLabel="Video model" emptyLabel="Model: OSM (LTX)"
              value={project.storyboard.videoModel ?? null}
              onChange={(videoModel) => edit((latest) => ({ ...latest, storyboard: { ...latest.storyboard, videoModel } }))} />
            <button type="button" className={layout === 'grid' ? styles.toggleOn : styles.toggle} aria-label="Grid view" onClick={() => setLayout('grid')}><LayoutGrid size={16} /></button>
            <button type="button" className={layout === 'list' ? styles.toggleOn : styles.toggle} aria-label="List view" onClick={() => setLayout('list')}><List size={16} /></button>
            {missing.length > 0 ? (
              <Button appearance="neutral" hierarchy="secondary" size="sm" label={`Generate ${missing.length} missing`} leftIcon={<Sparkles size={14} />} disabled={busy} onClick={() => void generate(missing.map((scene) => scene.id))} />
            ) : null}
            <Button appearance="neutral" hierarchy="secondary" size="sm" label="Import videos" leftIcon={<Upload size={14} />} disabled={busy}
              onClick={() => void upload('video', true, (paths, deps) => importScenes(paths, deps, targetEpisodeId(selected)))} />
            <Button appearance="neutral" hierarchy="secondary" size="sm" label="Add scene" leftIcon={<Plus size={14} />} onClick={addNewScene} />
          </div>
          {message ? <p className={styles.message}>{message}</p> : null}
          {scenes.length === 0 ? <p className={styles.muted}>No scenes in {episode ? episode.title : 'this view'} yet. Add a scene or import videos.</p> : null}

          <div className={layout === 'grid' ? styles.grid : styles.list}>
            {visible.map((scene) => {
              const index = scenes.indexOf(scene)
              const take = currentVersion(project, scene)
              const thumb = take?.smallThumbnailPath ?? take?.bigThumbnailPath
              const start = thumb ? null : sceneStartImage(project, scene)
              return (
                <div
                  key={scene.id}
                  role="button"
                  tabIndex={0}
                  className={scene.id === selected?.id ? styles.cardSelected : styles.card}
                  onClick={() => { setPlaylist(null); setSelectedId(scene.id) }}
                  onKeyDown={(event) => { if (event.key === 'Enter') setSelectedId(scene.id) }}
                  data-testid="storyboard-scene"
                >
                  <div className={styles.thumb}>
                    {thumb ? <img src={pathToFileUrl(thumb)} alt="" /> : start ? (
                      <>
                        <img src={pathToFileUrl(start.smallThumbnailPath ?? start.path)} alt="" />
                        <span className={styles.startTag}>Start image</span>
                      </>
                    ) : <div className={styles.thumbEmpty}>{scene.pendingGenerationId ? 'Generating…' : 'No version'}</div>}
                    <span className={styles.badgeSlot}><Badge appearance={STATUS_BADGE[scene.status]} size="sm" text={STATUS_LABEL[scene.status]} /></span>
                    <span className={styles.duration}>{formatTime(scene.duration)}</span>
                    {scene.pendingGenerationId ? <span className={styles.generating}><RefreshCw size={12} className={styles.spin} /> Generating</span> : null}
                  </div>
                  <div className={styles.cardBody}>
                    <div className={styles.cardTitleRow}>
                      <span className={styles.cardTitle}>Scene {sceneNumber(index)} · {scene.title}</span>
                      <button type="button" className={styles.iconButton} aria-label={`More for ${scene.title}`}
                        onClick={(event) => { event.stopPropagation(); setMenuSceneId(menuSceneId === scene.id ? null : scene.id) }}>
                        <MoreHorizontal size={16} />
                      </button>
                    </div>
                    {menuSceneId === scene.id ? (
                      <div className={styles.menu} onClick={(event) => event.stopPropagation()}>
                        <button type="button" onClick={() => { edit((latest) => duplicateScene(latest, scene.id)); setMenuSceneId(null) }}><Copy size={14} /> Duplicate</button>
                        <button type="button" disabled={index === 0} onClick={() => { moveNextTo(scene.id, scenes[index - 1]); setMenuSceneId(null) }}><ChevronLeft size={14} /> Move earlier</button>
                        <button type="button" disabled={index === scenes.length - 1} onClick={() => { moveNextTo(scene.id, scenes[index + 1]); setMenuSceneId(null) }}><ChevronRight size={14} /> Move later</button>
                        {[...project.episodes.filter((item) => item.id !== scene.episodeId), ...(scene.episodeId ? [null] : [])].map((target) => (
                          <button type="button" key={target?.id ?? 'none'} onClick={() => { edit((latest) => setSceneEpisode(latest, scene.id, target?.id ?? null)); setMenuSceneId(null) }}>
                            <Film size={14} /> Move to {target ? target.title : 'no episode'}
                          </button>
                        ))}
                        <button type="button" className={styles.danger} onClick={() => {
                          setMenuSceneId(null)
                          if (window.confirm(`Delete scene "${scene.title}"? Its generated videos stay in the project's assets.`)) edit((latest) => deleteScene(latest, scene.id))
                        }}><Trash2 size={14} /> Delete scene</button>
                      </div>
                    ) : null}
                    <p className={styles.line}><span>Prompt</span>{scene.prompt || '—'}</p>
                    <p className={styles.line}><span>Dialog</span>{scene.dialog || '—'}</p>
                    {scene.lastError ? <p className={styles.error}>{scene.lastError}</p> : null}
                  </div>
                </div>
              )
            })}
          </div>
        </section>

        <section className={styles.strip} aria-label="Project timeline">
          <div className={styles.stripHeader}>{episode ? episode.title : 'Project Timeline'} · {formatTime(totalSeconds)} ({scenes.length} scenes)</div>
          <div className={styles.stripActs}>
            {acts.map((group, groupIndex) => (
              <div key={`${group.act}-${groupIndex}`} className={styles.act} style={{ flexGrow: group.scenes.reduce((sum, item) => sum + item.scene.duration, 0) }}>
                <div className={styles.actLabel}>{group.act || 'No act'}</div>
                <div className={styles.actScenes}>
                  {group.scenes.map(({ scene, index }) => {
                    const take = currentVersion(project, scene)
                    const thumb = take?.smallThumbnailPath ?? take?.bigThumbnailPath
                    return (
                      <button type="button" key={scene.id} className={scene.id === selected?.id ? styles.stripItemOn : styles.stripItem}
                        style={{ flexGrow: scene.duration }} onClick={() => { setPlaylist(null); setSelectedId(scene.id) }} aria-label={`Scene ${sceneNumber(index)}`}>
                        {thumb ? <img src={pathToFileUrl(thumb)} alt="" /> : null}
                        <span>{sceneNumber(index)} · {formatTime(scene.duration)}</span>
                      </button>
                    )
                  })}
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>

      {selected ? (
        <aside className={styles.panel} aria-label="Scene details">
          <div className={styles.panelHeader}>
            <h3>Scene {sceneNumber(selectedIndex)}</h3>
            <Badge appearance={STATUS_BADGE[selected.status]} size="sm" text={STATUS_LABEL[selected.status]} />
          </div>
          <SceneField label="Title" value={selected.title} onSave={(title) => editScene(selected.id, { title })} />
          <div className={styles.row}>
            <label className={styles.field}>
              <span className={styles.fieldLabel}>Status</span>
              <select className={styles.select} value={selected.status} onChange={(event) => editScene(selected.id, { status: event.target.value as SceneStatus })}>
                {sceneStatusValues.map((status) => <option key={status} value={status}>{STATUS_LABEL[status]}</option>)}
              </select>
            </label>
            <label className={styles.field}>
              <span className={styles.fieldLabel}>Length</span>
              <select className={styles.select} value={selected.duration} onChange={(event) => editScene(selected.id, { duration: Number(event.target.value) })}>
                {sceneDurationValues.map((value) => <option key={value} value={value}>{value} s</option>)}
              </select>
            </label>
          </div>
          <SceneField label="Act" value={selected.act} placeholder="e.g. Act I — Setup" onSave={(act) => editScene(selected.id, { act })} />
          {project.episodes.length > 0 ? (
            <label className={styles.field}>
              <span className={styles.fieldLabel}>Episode</span>
              <select className={styles.select} value={selected.episodeId ?? ''} aria-label="Episode of this scene"
                onChange={(event) => edit((latest) => setSceneEpisode(latest, selected.id, event.target.value || null))}>
                <option value="">No episode</option>
                {project.episodes.map((item) => <option key={item.id} value={item.id}>{item.title}</option>)}
              </select>
            </label>
          ) : null}
          <SceneField label="Prompt" multiline value={selected.prompt} placeholder="What the camera sees: subject, action, setting, lighting, camera." onSave={(prompt) => editScene(selected.id, { prompt })} />
          <SceneField label="Dialog" multiline value={selected.dialog} placeholder={'Eva: "It\'s even more alone than I imagined."'} onSave={(dialog) => editScene(selected.id, { dialog })} />
          <SceneField label="Shot notes" multiline value={selected.shotNotes} placeholder="Shot, mood, lighting, camera, VFX. Notes only; not sent to the model." onSave={(shotNotes) => editScene(selected.id, { shotNotes })} />

          <div className={styles.field}>
            <span className={styles.fieldLabel}>Ingredients ({selected.ingredientIds.length})</span>
            <div className={styles.chips}>
              {sceneIngredients(project, selected).map((ingredient) => {
                const image = mainImage(ingredient)
                return (
                  <span key={ingredient.id} className={styles.chip} title={`${INGREDIENT_TYPE_LABEL[ingredient.type]}: ${ingredient.promptSnippet || 'no prompt snippet'}`}>
                    {image ? <img src={pathToFileUrl(image.smallThumbnailPath ?? image.path)} alt="" /> : null}
                    {ingredient.name}
                    <button type="button" aria-label={`Remove ${ingredient.name}`} onClick={() => edit((latest) => unlinkIngredient(latest, selected.id, ingredient.id))}>×</button>
                  </span>
                )
              })}
            </div>
            {project.ingredients.length ? (
              <select className={styles.select} value="" aria-label="Add ingredient"
                onChange={(event) => { if (event.target.value) edit((latest) => linkIngredient(latest, selected.id, event.target.value)) }}>
                <option value="">Add ingredient…</option>
                {project.ingredients.filter((ingredient) => !selected.ingredientIds.includes(ingredient.id)).map((ingredient) => (
                  <option key={ingredient.id} value={ingredient.id}>{ingredient.name} ({INGREDIENT_TYPE_LABEL[ingredient.type]})</option>
                ))}
              </select>
            ) : <p className={styles.muted}>Create characters, locations and more in the Ingredients tab.</p>}
          </div>
          <label className={styles.field}>
            <span className={styles.fieldLabel}>Start frame</span>
            <select className={styles.select} value={selected.startFrameIngredientId ?? ''}
              onChange={(event) => edit((latest) => setStartFrame(latest, selected.id, event.target.value || null))}>
              <option value="">Text only (no start image)</option>
              {sceneIngredients(project, selected).filter((ingredient) => mainImage(ingredient)).map((ingredient) => (
                <option key={ingredient.id} value={ingredient.id}>Main image of {ingredient.name}</option>
              ))}
            </select>
          </label>
          <Button appearance="neutral" hierarchy="secondary" size="sm" label="Upload start image" leftIcon={<ImagePlus size={14} />} disabled={busy}
            onClick={() => void upload('image', false, ([path], deps) => uploadStartImage(selected.id, path, deps))} />
          <label className={styles.field}>
            <span className={styles.fieldLabel}>Video model</span>
            <VideoModelSelect className={styles.select} ariaLabel="Video model for this scene"
              emptyLabel={`Same as storyboard (${project.storyboard.videoModel?.label ?? 'OSM (LTX)'})`}
              value={selected.videoModel ?? null} onChange={(videoModel) => editScene(selected.id, { videoModel })} />
          </label>
          <p className={styles.muted} data-testid="scene-generation-mode">{(() => {
            const comfyModel = sceneVideoModel(project, selected)
            if (comfyModel) return `Renders with ${comfyModel.label} on ComfyUI, from the start frame and linked ingredient images it can use.`
            const mode = sceneGenerationMode(project, selected)
            if (mode.kind === 'start-frame') return 'Generates image-to-video from the start frame.'
            if (mode.kind === 'ingredients') {
              return `Generates with the Ingredients LoRA from ${mode.references.length} reference image${mode.references.length === 1 ? '' : 's'} (${mode.references.map(({ ingredient }) => ingredient.name).join(', ')}), strength ${mode.strength.toFixed(2)}.`
            }
            return 'Generates text-to-video. Link ingredients with images to keep their look.'
          })()}</p>
          {swappableCharacters(project, selected).length ? (
            <label className={styles.field}>
              <span className={styles.fieldLabel}>Swap character</span>
              <select className={styles.select} value="" aria-label="Swap the person in this scene's video for a character"
                disabled={busy || !selectedTake || selected.pendingGenerationId !== null}
                onChange={(event) => { if (event.target.value) void swapCharacter(selected.id, event.target.value) }}>
                <option value="">{selectedTake ? 'Swap the person for…' : 'Generate a version first'}</option>
                {swappableCharacters(project, selected).map((ingredient) => (
                  <option key={ingredient.id} value={ingredient.id}>{ingredient.name}</option>
                ))}
              </select>
              <span className={styles.muted}>Replaces the main person in the current version through OpenJutsu. The result is the next version.</span>
            </label>
          ) : null}

          <div className={styles.versions}>
            <span className={styles.fieldLabel}>Versions ({versions.length})</span>
            {versions.length === 0 ? <p className={styles.muted}>None yet.</p> : null}
            {versions.map((version) => (
              <div key={version.index} className={version.current ? styles.versionOn : styles.version}>
                {version.take.smallThumbnailPath ? <img src={pathToFileUrl(version.take.smallThumbnailPath)} alt="" /> : <span className={styles.versionThumb} />}
                <span className={styles.versionText}>v{version.index + 1} · {new Date(version.take.createdAt).toLocaleString()}</span>
                {version.current ? <Badge appearance="brand" size="xs" text="Current" /> : (
                  <button type="button" className={styles.linkButton} onClick={() => edit((latest) => setCurrentVersion(latest, selected.id, version.index))}>Use</button>
                )}
              </div>
            ))}
          </div>

          {selected.lastError ? <p className={styles.error}>{selected.lastError}</p> : null}
          <div className={styles.panelActions}>
            <Button
              appearance="brand"
              hierarchy="primary"
              size="md"
              label={selected.pendingGenerationId ? 'Generating…' : versions.length ? 'Regenerate' : 'Generate'}
              leftIcon={<Sparkles size={14} />}
              disabled={busy || selected.pendingGenerationId !== null || !selected.prompt.trim()}
              onClick={() => void generate([selected.id])}
            />
            <Button appearance="neutral" hierarchy="secondary" size="md" label="Upload video" leftIcon={<Upload size={14} />}
              disabled={busy || selected.pendingGenerationId !== null}
              onClick={() => void upload('video', false, ([path], deps) => uploadSceneVersion(selected.id, path, deps))} />
            <Button appearance="neutral" hierarchy="secondary" size="md" label="Open in Timeline" leftIcon={<Film size={14} />} onClick={openInTimeline} />
          </div>
        </aside>
      ) : null}
    </div>
  )
}
