/**
 * OSM: Videos. Every video model in the user's ComfyUI (Wan 2.1 / 2.2, MiniMax H3), with LoRAs,
 * start frames and reference images. Clips run through OSM's generation queue (backend
 * services/features/video/comfy_video.py) and land with the other generations in Assets.
 * OSM's own LTX models stay in Gen Space and the storyboard.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, Clapperboard, FolderOpen, ImageIcon, RefreshCw, X } from 'lucide-react'

import { Button } from '@/ds/Button/Button'
import { ApiClient } from '../../lib/api-client'
import { pathToFileUrl } from '../../lib/file-url'
import { imageFailureText, parseSeed } from './image-studio-model'
import { LoraRows, type LoraRow } from './ImageStudioPage'
import {
  type Orientation,
  VIDEO_MAX_LORAS,
  type VideoFamilyDefaults,
  type VideoModelEntry,
  type VideoStudioCatalog,
  addReferences,
  canHaveVoice,
  keepBackground,
  referenceInputs,
  voiceInputs,
  clampSeconds,
  expectedWait,
  videoFormError,
  videoModelKey,
  videoSize,
} from './video-studio-model'
import styles from './ImageStudioPage.module.scss'
import videoStyles from './VideoStudioPage.module.scss'

type Job = {
  key: string
  id: string | null
  label: string
  state: 'queued' | 'running' | 'done' | 'failed'
  path?: string
  message?: string
}

const POLL_MS = 3000
const IMAGE_FILTERS = [{ name: 'Image', extensions: ['png', 'jpg', 'jpeg', 'webp'] }]
const AUDIO_FILTERS = [{ name: 'Audio', extensions: ['wav', 'mp3', 'm4a', 'flac', 'ogg'] }]

async function assetIdFor(path: string): Promise<string> {
  const imported = await ApiClient.ingestAsset({ path })
  if (!imported.ok) throw new Error(`Could not use ${path.split(/[\\/]/).pop()}: ${imported.error.message}`)
  return imported.data.id
}

async function pickAudio(): Promise<string | null> {
  const paths = await window.electronAPI.showOpenFileDialog({
    title: 'Choose a voice clip (about 5 seconds of this person speaking)',
    filters: AUDIO_FILTERS,
    properties: ['openFile'],
  })
  return paths?.[0] ?? null
}

async function pickImages(multiple: boolean): Promise<string[]> {
  const paths = await window.electronAPI.showOpenFileDialog({
    title: 'Choose an image',
    filters: IMAGE_FILTERS,
    properties: multiple ? ['openFile', 'multiSelections'] : ['openFile'],
  })
  return paths ?? []
}

export function VideoStudioScreen() {
  const [catalog, setCatalog] = useState<VideoStudioCatalog | null>(null)
  const [catalogError, setCatalogError] = useState<string | null>(null)
  const [modelKey, setModelKey] = useState<string | null>(null)
  const [prompt, setPrompt] = useState('')
  const [negative, setNegative] = useState('')
  const [sound, setSound] = useState('')
  const [loras, setLoras] = useState<LoraRow[]>([])
  const [startFrame, setStartFrame] = useState<string | null>(null)
  const [references, setReferences] = useState<string[]>([])
  // OSM: which reference is the place, for a family with a background slot.
  const [backgroundPick, setBackgroundPick] = useState<string | null>(null)
  // OSM: a voice clip per reference image (LTX multi-subject reference keeps subject 1 and 2's voices).
  const [voicePicks, setVoicePicks] = useState<Record<string, string>>({})
  const [orientation, setOrientation] = useState<Orientation>('portrait')
  const [seconds, setSeconds] = useState(5)
  const [fast, setFast] = useState(true)
  const [seedText, setSeedText] = useState('')
  const [jobs, setJobs] = useState<Job[]>([])
  const [busy, setBusy] = useState(false)
  const [freeing, setFreeing] = useState(false)
  const [freeMessage, setFreeMessage] = useState<string | null>(null)

  const loadCatalog = useCallback(async () => {
    setCatalog(null)
    setCatalogError(null)
    const result = await ApiClient.getVideoStudioCatalog()
    if (result.ok) setCatalog(result.data)
    else setCatalogError(result.error.message)
  }, [])
  useEffect(() => { void loadCatalog() }, [loadCatalog])

  const freeComfy = async () => {
    setFreeing(true)
    setFreeMessage(null)
    const result = await ApiClient.freeComfyUI()
    setFreeMessage(result.ok ? result.data.message : result.error.message)
    setFreeing(false)
    void loadCatalog()
    // Windows returns the freed RAM a second or two after ComfyUI answers.
    window.setTimeout(() => { void loadCatalog() }, 3000)
  }

  const model: VideoModelEntry | null = useMemo(
    () => catalog?.models.find((entry) => videoModelKey(entry) === modelKey) ?? null,
    [catalog, modelKey],
  )
  const defaults: VideoFamilyDefaults | null = useMemo(
    () => (model ? catalog?.families.find((f) => f.family === model.family) ?? null : null),
    [catalog, model],
  )

  const pickModel = (key: string) => {
    setModelKey(key)
    setLoras([])
    const entry = catalog?.models.find((candidate) => videoModelKey(candidate) === key)
    const next = entry ? catalog?.families.find((f) => f.family === entry.family) : null
    if (!next) return
    setSeconds(next.durationSeconds)
    setOrientation(next.height > next.width ? 'portrait' : 'landscape')
    if (next.startFrame === 'none') setStartFrame(null)
    if (next.references === 'none') setReferences([])
    if (!next.backgroundSlot) setBackgroundPick(null)
    if (!next.voiceSlots) setVoicePicks({})
  }

  const background = keepBackground(backgroundPick, references, defaults)
  const size = defaults ? videoSize(defaults, orientation) : null
  const error = videoFormError({ prompt, model, defaults, startFrame, references: references.length, loras })
  const canGenerate = !busy && error === null && catalog !== null && catalog.comfyuiReachable
  const lowRam = model !== null && catalog?.freeRamGb != null && catalog.freeRamGb < model.minFreeRamGb

  const generate = async () => {
    if (!canGenerate || model === null || defaults === null || size === null) return
    setBusy(true)
    const label = `${model.label} · ${seconds}s`
    const key = `${Date.now()}-${Math.random()}`
    try {
      const startId = startFrame ? await assetIdFor(startFrame) : null
      const chosen = referenceInputs(references, background, defaults)
      const referenceIds = await Promise.all(chosen.subjects.map(assetIdFor))
      const backgroundId = chosen.background ? await assetIdFor(chosen.background) : null
      const voiceIds = await Promise.all(voiceInputs(references, background, voicePicks, defaults)
        .map(async (voice) => ({ subject: voice.subject, assetId: await assetIdFor(voice.path) })))
      const result = await ApiClient.createComfyVideo({
        contract_version: 1,
        params: {
          prompt,
          negativePrompt: defaults.usesNegativePrompt ? negative : '',
          soundPrompt: defaults.hasAudio ? sound : '',
          model: model.name,
          family: model.family,
          source: model.source,
          loras,
          fast,
          width: size.width,
          height: size.height,
          durationSeconds: seconds,
          steps: null,
          cfg: null,
          seed: parseSeed(seedText),
        },
        inputs: {
          startFrame: startId ? { assetId: startId } : null,
          references: referenceIds.map((assetId) => ({ assetId })),
          background: backgroundId ? { assetId: backgroundId } : null,
          voices: voiceIds,
        },
      })
      const job: Job = result.ok
        ? { key, id: result.data.id, label, state: 'queued' }
        : { key, id: null, label, state: 'failed', message: result.error.message }
      setJobs((previous) => [job, ...previous])
    } catch (err) {
      setJobs((previous) => [{ key, id: null, label, state: 'failed', message: err instanceof Error ? err.message : String(err) }, ...previous])
    } finally {
      setBusy(false)
    }
  }

  useFollowJobs(jobs, setJobs)

  return (
    <div className={styles.root}>
      <div className={styles.form}>
        <StatusLine catalog={catalog} error={catalogError} onRetry={() => void loadCatalog()} />
        {catalog?.comfyuiReachable ? (
          <div className={styles.row}>
            <span className={`${styles.muted} ${styles.grow}`}>
              After each clip ComfyUI {catalog.releaseMode === 'keep' ? 'keeps its models loaded' : catalog.releaseMode === 'free' ? 'frees its models (add-on)' : 'restarts'}
              {' '}(Settings, Character Swap section).
              {!catalog.freeAddonInstalled && !catalog.restartScriptSet ? ' Nothing can free ComfyUI yet: install the osm_free_vram add-on or set a restart script.' : ''}
            </span>
            <Button appearance="neutral" hierarchy="secondary" size="sm" label={freeing ? 'Freeing…' : 'Free ComfyUI memory'}
              disabled={freeing} onClick={() => void freeComfy()} />
          </div>
        ) : null}
        {freeMessage ? <span className={styles.muted}>{freeMessage}</span> : null}

        <section className={styles.field}>
          <label className={styles.label} htmlFor="vid-model">Model</label>
          <select id="vid-model" className={styles.select} value={modelKey ?? ''} onChange={(e) => pickModel(e.target.value)}>
            <option value="" disabled>Choose a video model…</option>
            {catalog?.families.map((f) => {
              const models = catalog.models.filter((entry) => entry.family === f.family)
              return models.length > 0 ? (
                <optgroup key={f.family} label={f.label}>
                  {models.map((entry) => <option key={videoModelKey(entry)} value={videoModelKey(entry)}>{entry.label}</option>)}
                </optgroup>
              ) : null
            })}
          </select>
          {defaults ? (
            <span className={styles.muted}>
              {defaults.hasAudio ? 'Makes picture and sound together. ' : ''}
              {expectedWait(defaults, fast)}. Needs about {model?.minFreeRamGb} GB of free RAM to start.
            </span>
          ) : null}
          {lowRam ? (
            <span className={styles.error}>
              Only {catalog?.freeRamGb} GB of RAM is free now, so this model will be refused.
              {model?.source === 'unet_gguf' ? ' Close other programs first.' : ' A GGUF build of it needs far less RAM.'}
            </span>
          ) : null}
        </section>

        <section className={styles.field}>
          <label className={styles.label} htmlFor="vid-prompt">Prompt</label>
          <textarea id="vid-prompt" className={styles.textarea} value={prompt} maxLength={8000}
            placeholder={defaults?.family === 'h3' ? 'Describe the shot: who does what, what they say' : 'Describe the shot and the motion'}
            onChange={(e) => setPrompt(e.target.value)} />
          {defaults?.usesNegativePrompt ? (
            <textarea className={styles.textarea} value={negative} maxLength={2000} aria-label="Negative prompt"
              placeholder="Negative prompt (blank uses a standard one)" onChange={(e) => setNegative(e.target.value)} />
          ) : null}
          {defaults?.hasAudio ? (
            <textarea className={styles.textarea} value={sound} maxLength={1000} aria-label="Sound"
              placeholder="Sound: what should be heard (blank lets the model choose)" onChange={(e) => setSound(e.target.value)} />
          ) : null}
        </section>

        {defaults && defaults.startFrame !== 'none' ? (
          <section className={styles.field}>
            <span className={styles.label}>{defaults.startFrame === 'required' ? 'Start frame' : 'Start frame (optional)'}</span>
            {startFrame ? (
              <div className={styles.refs}>
                <div className={styles.ref}>
                  <img src={pathToFileUrl(startFrame)} alt="Start frame" />
                  <button type="button" className={styles.iconButton} aria-label="Remove start frame" onClick={() => setStartFrame(null)}><X size={12} /></button>
                </div>
              </div>
            ) : (
              <Button appearance="neutral" hierarchy="secondary" size="sm" label="Choose image" leftIcon={<ImageIcon size={14} />}
                onClick={() => void pickImages(false).then((paths) => paths[0] && setStartFrame(paths[0]))} />
            )}
          </section>
        ) : null}

        {defaults && defaults.references !== 'none' ? (
          <section className={styles.field}>
            <span className={styles.label}>Reference images (faces, places, things to keep)</span>
            <div className={styles.refs}>
              {references.map((path) => (
                <div key={path} className={styles.ref}>
                  <img src={pathToFileUrl(path)} alt="Reference" />
                  <button type="button" className={styles.iconButton} aria-label="Remove reference"
                    onClick={() => {
                      setReferences((current) => current.filter((p) => p !== path))
                      setVoicePicks(({ [path]: _dropped, ...rest }) => rest)
                    }}><X size={12} /></button>
                  {defaults.backgroundSlot ? (
                    <button type="button" className={`${videoStyles.backgroundToggle} ${background === path ? videoStyles.backgroundOn : ''}`}
                      aria-pressed={background === path}
                      title={background === path ? 'This image is the place (background slot)' : 'Use this image as the place (background slot)'}
                      onClick={() => setBackgroundPick(background === path ? null : path)}>Background</button>
                  ) : null}
                  {canHaveVoice(path, references, background, defaults) ? (
                    <button type="button" className={`${videoStyles.voiceToggle} ${voicePicks[path] ? videoStyles.backgroundOn : ''}`}
                      aria-pressed={Boolean(voicePicks[path])}
                      title={voicePicks[path] ? `Voice: ${voicePicks[path].split(/[\\/]/).pop()} (click to remove)` : 'Give this person a voice (about 5 s of audio)'}
                      onClick={() => {
                        if (voicePicks[path]) setVoicePicks(({ [path]: _dropped, ...rest }) => rest)
                        else void pickAudio().then((audio) => audio && setVoicePicks((current) => ({ ...current, [path]: audio })))
                      }}>Voice</button>
                  ) : null}
                </div>
              ))}
            </div>
            {references.length < defaults.maxReferences ? (
              <Button appearance="neutral" hierarchy="secondary" size="sm" label="Add image" leftIcon={<ImageIcon size={14} />}
                onClick={() => void pickImages(true).then((paths) =>
                  setReferences((current) => addReferences(current, paths, defaults)))} />
            ) : null}
          </section>
        ) : null}

        {defaults ? (
          <LoraRows rows={loras} choices={catalog?.loras ?? []} max={VIDEO_MAX_LORAS} onChange={setLoras}
            emptyHint="No Wan or H3 LoRAs in ComfyUI's loras folders yet." onRefresh={() => void loadCatalog()} />
        ) : null}

        {defaults ? (
          <section className={styles.grid2}>
            <label className={styles.small}>Shape
              <select className={styles.select} value={orientation} onChange={(e) => setOrientation(e.target.value as Orientation)}>
                <option value="portrait">Portrait</option>
                <option value="landscape">Landscape</option>
              </select>
            </label>
            <label className={styles.small}>Length (seconds, up to {defaults.maxSeconds})
              <input className={styles.input} type="number" min={1} max={defaults.maxSeconds} step={0.5} value={seconds}
                onChange={(e) => setSeconds(Number(e.target.value))} onBlur={() => setSeconds(clampSeconds(seconds, defaults))} />
            </label>
            <label className={styles.small}>Seed (blank = random)
              <input className={styles.input} inputMode="numeric" value={seedText} placeholder="random" onChange={(e) => setSeedText(e.target.value)} />
            </label>
            {defaults.fastAvailable ? (
              <label className={videoStyles.check}>
                <input type="checkbox" checked={fast} onChange={(e) => setFast(e.target.checked)} disabled={defaults.family === 'h3'} />
                Fast ({defaults.fastSteps} steps, speed LoRA)
              </label>
            ) : <span className={styles.muted}>{defaults.steps} steps (no speed LoRA for this model)</span>}
          </section>
        ) : null}
        {size ? <span className={styles.muted}>{size.width} × {size.height}, {defaults?.fps} fps</span> : null}

        {error && prompt.length > 0 ? <span className={styles.error}>{error}</span> : null}
        <Button appearance="brand" hierarchy="primary" size="md" label={busy ? 'Sending…' : 'Generate clip'}
          leftIcon={<Clapperboard size={16} />} disabled={!canGenerate} onClick={() => void generate()} />
        <span className={styles.muted}>
          Clips wait in OSM's queue behind other renders and run one at a time. A job stops itself if RAM runs low.
          Finished clips are also in Assets.
        </span>
      </div>

      <div className={`${styles.preview} ${styles.results}`}>
        {jobs.length === 0 ? (
          <div className={styles.empty}>Pick a video model, write a prompt and generate. Clips appear here.</div>
        ) : (
          <div className={`${styles.gallery} ${videoStyles.single}`}>
            {jobs.map((job) => <JobCard key={job.key} job={job} />)}
          </div>
        )}
      </div>
    </div>
  )
}

/** Poll each unfinished job until it ends. */
function useFollowJobs(jobs: Job[], setJobs: (update: (jobs: Job[]) => Job[]) => void) {
  const jobsRef = useRef(jobs)
  jobsRef.current = jobs
  const open = jobs.filter((job) => job.id !== null && (job.state === 'queued' || job.state === 'running')).length
  useEffect(() => {
    if (open === 0) return
    let stopped = false
    const check = async () => {
      for (const job of jobsRef.current) {
        if (stopped || job.id === null || (job.state !== 'queued' && job.state !== 'running')) continue
        const fetched = await ApiClient.getGeneration(job.id)
        if (stopped || !fetched.ok) continue
        const generation = fetched.data
        let next: Partial<Job> | null = null
        if (generation.status === 'succeeded') {
          const output = generation.outputs.find((candidate) => candidate.media_kind === 'video')
          next = output ? { state: 'done', path: output.path } : { state: 'failed', message: 'No video was made.' }
        } else if (generation.status === 'failed' || generation.status === 'cancelled') {
          let reason: string | null = null
          if (generation.status === 'failed') {
            const fetchedReason = await ApiClient.getVideoStudioFailure(job.id)
            reason = fetchedReason.ok ? fetchedReason.data.message ?? generation.error_code ?? null : generation.error_code ?? null
          }
          next = { state: 'failed', message: imageFailureText(generation.status, reason) }
        } else if (generation.status === 'running' || generation.status === 'cancelling') {
          next = job.state === 'running' ? null : { state: 'running' }
        }
        if (next && !stopped) {
          const update = next
          setJobs((current) => current.map((item) => (item.key === job.key ? { ...item, ...update } : item)))
        }
      }
    }
    const timer = setInterval(() => void check(), POLL_MS)
    void check()
    return () => { stopped = true; clearInterval(timer) }
  }, [open, setJobs])
}

function JobCard({ job }: { job: Job }) {
  return (
    <div className={styles.card}>
      {job.state === 'done' && job.path ? (
        <video className={videoStyles.video} src={pathToFileUrl(job.path)} controls loop playsInline />
      ) : job.state === 'failed' ? (
        <div className={`${styles.placeholder} ${styles.statusBad}`}><AlertCircle size={14} /> {job.message}</div>
      ) : (
        <div className={styles.placeholder}><RefreshCw size={14} className={styles.spin} /> {job.state === 'queued' ? 'Waiting in the queue…' : 'Rendering… (minutes)'}</div>
      )}
      <div className={styles.row}>
        <span className={`${styles.caption} ${styles.grow}`} title={job.path ?? job.label}>{job.label}</span>
        {job.path ? (
          <button type="button" className={styles.iconButton} aria-label="Show in folder" title="Show in folder"
            onClick={() => void window.electronAPI.showItemInFolder({ filePath: job.path! })}><FolderOpen size={13} /></button>
        ) : null}
      </div>
    </div>
  )
}

function StatusLine({ catalog, error, onRetry }: { catalog: VideoStudioCatalog | null; error: string | null; onRetry: () => void }) {
  if (error) {
    return (
      <div className={`${styles.status} ${styles.statusBad}`}>
        <AlertCircle size={14} /> <span>{error}</span>
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Try again" onClick={onRetry} />
      </div>
    )
  }
  if (catalog === null) return <div className={styles.status}><RefreshCw size={14} className={styles.spin} /> Reading your video models…</div>
  if (catalog.comfyuiReachable) {
    return (
      <div className={styles.status}>
        <CheckCircle2 size={14} className={styles.ok} /> ComfyUI ready: {catalog.models.length} video model{catalog.models.length === 1 ? '' : 's'}
        {catalog.freeRamGb != null ? `, ${catalog.freeRamGb} GB RAM free` : ''}
      </div>
    )
  }
  return (
    <div className={`${styles.status} ${styles.statusBad}`}>
      <AlertCircle size={14} />
      <span>{catalog.comfyuiError ?? 'ComfyUI is not reachable.'}</span>
      <Button appearance="neutral" hierarchy="secondary" size="sm" label="Check again" onClick={onRetry} />
    </div>
  )
}
