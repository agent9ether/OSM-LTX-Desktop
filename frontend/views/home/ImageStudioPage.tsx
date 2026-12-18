/**
 * OSM: Images. One place for every image model on this PC: OSM's own Z-Image Turbo, and the
 * image models in the user's ComfyUI (FLUX.2 Klein, SD 1.5 / SDXL checkpoints, Qwen Image
 * Edit), each with LoRAs. Images run through OSM's generation queue (backend
 * services/features/image/comfy_image.py) and land with the other generations in Assets.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { AlertCircle, CheckCircle2, FolderOpen, ImageIcon, Plus, RefreshCw, Sparkles, X } from 'lucide-react'

import { Button } from '@/ds/Button/Button'
import { ApiClient } from '../../lib/api-client'
import { pathToFileUrl } from '../../lib/file-url'
import {
  ASPECTS,
  type Aspect,
  COMFY_MAX_LORAS,
  type ComfyModelEntry,
  type FamilyDefaults,
  type ImageStudioCatalog,
  MAX_BATCH,
  MAX_REFERENCES,
  Z_IMAGE_ID,
  Z_IMAGE_MAX_LORAS,
  batchSeeds,
  formError,
  imageFailureText,
  imageSampling,
  parseSeed,
  sizeForAspect,
  snapSide,
} from './image-studio-model'
import styles from './ImageStudioPage.module.scss'

export type LoraRow = { name: string; strength: number }
type Job = {
  key: string
  id: string | null
  label: string
  state: 'queued' | 'running' | 'done' | 'failed'
  path?: string
  message?: string
  comfy: boolean
}

const POLL_MS = 2000
const IMAGE_FILTERS = [{ name: 'Image', extensions: ['png', 'jpg', 'jpeg', 'webp'] }]

const Z_IMAGE_DEFAULTS = { width: 1024, height: 1024 }

function modelKey(entry: ComfyModelEntry): string {
  return `${entry.source}:${entry.name}`
}

async function assetIdFor(path: string): Promise<string> {
  const imported = await ApiClient.ingestAsset({ path })
  if (!imported.ok) throw new Error(`Could not use ${path.split(/[\\/]/).pop()}: ${imported.error.message}`)
  return imported.data.id
}

export function ImageStudioScreen() {
  const [catalog, setCatalog] = useState<ImageStudioCatalog | null>(null)
  const [catalogError, setCatalogError] = useState<string | null>(null)
  const [modelId, setModelId] = useState<string | null>(Z_IMAGE_ID)
  const [prompt, setPrompt] = useState('')
  const [negative, setNegative] = useState('')
  const [encoder, setEncoder] = useState<string>('')
  const [loras, setLoras] = useState<LoraRow[]>([])
  const [references, setReferences] = useState<string[]>([])
  const [aspect, setAspect] = useState<Aspect>('1:1')
  const [longSide, setLongSide] = useState(1024)
  const [steps, setSteps] = useState(4)
  const [cfg, setCfg] = useState(1)
  // OSM: run the model's speed LoRA when it has one (Qwen Image 2.1 Turbo).
  const [fast, setFast] = useState(true)
  const [seedText, setSeedText] = useState('')
  const [count, setCount] = useState(1)
  const [jobs, setJobs] = useState<Job[]>([])
  const [busy, setBusy] = useState(false)
  const [zoom, setZoom] = useState<string | null>(null)

  const loadCatalog = useCallback(async () => {
    setCatalog(null)
    setCatalogError(null)
    const result = await ApiClient.getImageStudioCatalog()
    if (result.ok) setCatalog(result.data)
    else setCatalogError(result.error.message)
  }, [])
  useEffect(() => { void loadCatalog() }, [loadCatalog])

  const comfyModel = useMemo(
    () => catalog?.models.find((entry) => modelKey(entry) === modelId) ?? null,
    [catalog, modelId],
  )
  const family: FamilyDefaults | null = useMemo(
    () => (comfyModel ? catalog?.families.find((f) => f.family === comfyModel.family) ?? null : null),
    [catalog, comfyModel],
  )
  const isZImage = modelId === Z_IMAGE_ID
  const loraChoices = isZImage ? catalog?.zImageLoras ?? [] : catalog?.comfyLoras ?? []
  const maxLoras = isZImage ? Z_IMAGE_MAX_LORAS : COMFY_MAX_LORAS
  const referenceRule = family?.referenceImages ?? 'none'
  const sampling = imageSampling(family, fast, steps, cfg)
  const showNegative = family !== null && (family.usesNegativePrompt || sampling.cfg > 1)
  const size = sizeForAspect(aspect, longSide)

  // A new model starts from its family's settings; LoRAs of another loader do not carry over.
  const pickModel = (id: string) => {
    setModelId(id)
    setLoras([])
    const entry = catalog?.models.find((candidate) => modelKey(candidate) === id)
    const defaults = entry ? catalog?.families.find((f) => f.family === entry.family) : null
    if (defaults) {
      setSteps(defaults.steps)
      setCfg(defaults.cfg)
      setEncoder(defaults.textEncoder ?? '')
      setLongSide(Math.max(defaults.width, defaults.height))
      if (defaults.referenceImages === 'none') setReferences([])
    } else {
      setLongSide(Math.max(Z_IMAGE_DEFAULTS.width, Z_IMAGE_DEFAULTS.height))
      setReferences([])
    }
  }

  const error = formError({ prompt, modelId, references: references.length, referenceRule, loras })
  const comfyBlocked = !isZImage && catalog !== null && !catalog.comfyuiReachable
  const canGenerate = !busy && error === null && !comfyBlocked && catalog !== null

  const generate = async () => {
    if (!canGenerate || modelId === null) return
    setBusy(true)
    const seeds = batchSeeds(parseSeed(seedText), count)
    const label = isZImage ? 'Z-Image Turbo' : comfyModel?.label ?? modelId
    try {
      const referenceIds = await Promise.all(references.map(assetIdFor))
      const created: Job[] = []
      for (const seed of seeds) {
        const key = `${Date.now()}-${Math.random()}`
        const result = isZImage
          ? await ApiClient.createTextToImage({
              contract_version: 1,
              params: { prompt, promptProvenance: 'typed', width: size.width, height: size.height, seed, provider: 'local', loras },
            })
          : await ApiClient.createComfyImage({
              contract_version: 1,
              params: {
                prompt,
                negativePrompt: showNegative ? negative : '',
                model: comfyModel!.name,
                family: comfyModel!.family,
                source: comfyModel!.source,
                textEncoder: encoder || null,
                loras,
                width: size.width,
                height: size.height,
                steps: sampling.steps,
                cfg: sampling.cfg,
                fast: sampling.fast,
                seed,
              },
              inputs: { references: referenceIds.map((assetId) => ({ assetId })) },
            })
        created.push(result.ok
          ? { key, id: result.data.id, label, state: 'queued', comfy: !isZImage }
          : { key, id: null, label, state: 'failed', message: result.error.message, comfy: !isZImage })
      }
      setJobs((previous) => [...created.reverse(), ...previous])
    } catch (err) {
      setJobs((previous) => [{ key: `${Date.now()}`, id: null, label, state: 'failed', message: err instanceof Error ? err.message : String(err), comfy: !isZImage }, ...previous])
    } finally {
      setBusy(false)
    }
  }

  useFollowJobs(jobs, setJobs)

  return (
    <div className={styles.root}>
      <div className={styles.form}>
        <StatusLine catalog={catalog} error={catalogError} onRetry={() => void loadCatalog()} />

        <section className={styles.field}>
          <label className={styles.label} htmlFor="img-model">Model</label>
          <select id="img-model" className={styles.select} value={modelId ?? ''} onChange={(e) => pickModel(e.target.value)}>
            <option value={Z_IMAGE_ID}>Z-Image Turbo (OSM)</option>
            {catalog?.families.map((f) => {
              const models = catalog.models.filter((entry) => entry.family === f.family)
              return models.length > 0 ? (
                <optgroup key={f.family} label={`${f.label} (ComfyUI)`}>
                  {models.map((entry) => <option key={modelKey(entry)} value={modelKey(entry)}>{entry.label}</option>)}
                </optgroup>
              ) : null
            })}
          </select>
          {family?.family === 'qwen-image-edit' ? (
            <span className={styles.muted}>Edits an image: the result keeps the first image's size. Heavy on memory; close other big jobs first.</span>
          ) : null}
        </section>

        <section className={styles.field}>
          <label className={styles.label} htmlFor="img-prompt">Prompt</label>
          <textarea id="img-prompt" className={styles.textarea} value={prompt} maxLength={4000}
            placeholder="Describe the image" onChange={(e) => setPrompt(e.target.value)} />
          {showNegative ? (
            <textarea className={styles.textarea} value={negative} maxLength={2000} aria-label="Negative prompt"
              placeholder="Negative prompt (what to avoid)" onChange={(e) => setNegative(e.target.value)} />
          ) : null}
        </section>

        {family && family.textEncoders.length > 0 ? (
          <section className={styles.field}>
            <label className={styles.label} htmlFor="img-encoder">Text encoder</label>
            <select id="img-encoder" className={styles.select} value={encoder} onChange={(e) => setEncoder(e.target.value)}>
              {family.textEncoders.map((name) => (
                <option key={name} value={name}>{name === family.textEncoder ? `${name} (default)` : name}</option>
              ))}
            </select>
          </section>
        ) : null}

        <LoraRows rows={loras} choices={loraChoices} max={maxLoras} onChange={setLoras}
          emptyHint={isZImage
            ? `Put Z-Image LoRA files (.safetensors) in ${catalog?.zImageLorasDir ?? 'the image-loras folder'}, then refresh.`
            : 'No image LoRAs in ComfyUI\'s loras folders yet.'}
          onRefresh={() => void loadCatalog()} />

        {referenceRule !== 'none' ? (
          <section className={styles.field}>
            <span className={styles.label}>{referenceRule === 'required' ? 'Image to edit' : 'Reference images (optional)'}</span>
            <div className={styles.refs}>
              {references.map((path) => (
                <div key={path} className={styles.ref}>
                  <img src={pathToFileUrl(path)} alt="Reference" />
                  <button type="button" className={styles.iconButton} aria-label="Remove reference"
                    onClick={() => setReferences((current) => current.filter((p) => p !== path))}><X size={12} /></button>
                </div>
              ))}
            </div>
            {references.length < MAX_REFERENCES ? (
              <Button appearance="neutral" hierarchy="secondary" size="sm" label="Add image" leftIcon={<ImageIcon size={14} />}
                onClick={() => void window.electronAPI
                  .showOpenFileDialog({ title: 'Choose an image', filters: IMAGE_FILTERS, properties: ['openFile', 'multiSelections'] })
                  .then((paths) => paths && setReferences((current) => [...current, ...paths.filter((p) => !current.includes(p))].slice(0, MAX_REFERENCES)))} />
            ) : null}
          </section>
        ) : null}

        <section className={styles.field}>
          <span className={styles.label}>Size</span>
          {family?.family === 'qwen-image-edit' ? <span className={styles.muted}>Follows the image to edit.</span> : (
            <div className={styles.grid2}>
              <label className={styles.small}>Shape
                <select className={styles.select} value={aspect} onChange={(e) => setAspect(e.target.value as Aspect)}>
                  {ASPECTS.map((a) => <option key={a} value={a}>{a}</option>)}
                </select>
              </label>
              <label className={styles.small}>Long side (px)
                <input className={styles.input} type="number" min={256} max={2048} step={16} value={longSide}
                  onChange={(e) => setLongSide(Number(e.target.value))} onBlur={() => setLongSide(snapSide(longSide))} />
              </label>
            </div>
          )}
          {family?.family !== 'qwen-image-edit' ? <span className={styles.muted}>{size.width} × {size.height}</span> : null}
        </section>

        <section className={styles.grid2}>
          {!isZImage ? (
            <>
              <label className={styles.small}>Steps
                <input className={styles.input} type="number" min={1} max={100} value={sampling.steps} disabled={sampling.fast} onChange={(e) => setSteps(Math.max(1, Math.min(100, Number(e.target.value) || 1)))} />
              </label>
              <label className={styles.small}>CFG
                <input className={styles.input} type="number" min={0} max={30} step={0.5} value={sampling.cfg} disabled={sampling.fast} onChange={(e) => setCfg(Math.max(0, Math.min(30, Number(e.target.value) || 0)))} />
              </label>
              {family?.fastAvailable ? (
                <label className={styles.check}>
                  <input type="checkbox" checked={fast} onChange={(e) => setFast(e.target.checked)} /> Fast ({family.fastSteps} steps, Turbo LoRA)
                </label>
              ) : null}
            </>
          ) : null}
          <label className={styles.small}>Seed (blank = random)
            <input className={styles.input} inputMode="numeric" value={seedText} placeholder="random" onChange={(e) => setSeedText(e.target.value)} />
          </label>
          <label className={styles.small}>Images
            <input className={styles.input} type="number" min={1} max={MAX_BATCH} value={count} onChange={(e) => setCount(Math.max(1, Math.min(MAX_BATCH, Number(e.target.value) || 1)))} />
          </label>
        </section>

        {error && prompt.length > 0 ? <span className={styles.error}>{error}</span> : null}
        <Button appearance="brand" hierarchy="primary" size="md" label={busy ? 'Sending…' : count > 1 ? `Generate ${count} images` : 'Generate'}
          leftIcon={<Sparkles size={16} />} disabled={!canGenerate} onClick={() => void generate()} />
        <span className={styles.muted}>
          Images wait in OSM's queue behind video renders. ComfyUI models load on first use (a minute or more), then run fast.
          Finished images are also in Assets.
        </span>
      </div>

      <div className={`${styles.preview} ${styles.results}`}>
        {jobs.length === 0 ? (
          <div className={styles.empty}>Pick a model, write a prompt and generate. Results appear here.</div>
        ) : (
          <div className={styles.gallery}>
            {jobs.map((job) => <JobCard key={job.key} job={job} onZoom={setZoom} />)}
          </div>
        )}
      </div>
      {zoom ? (
        <div className={styles.lightbox} role="dialog" onClick={() => setZoom(null)}>
          <img src={pathToFileUrl(zoom)} alt="Generated" />
        </div>
      ) : null}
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
          const output = generation.outputs.find((candidate) => candidate.media_kind === 'image')
          next = output ? { state: 'done', path: output.path } : { state: 'failed', message: 'No image was made.' }
        } else if (generation.status === 'failed' || generation.status === 'cancelled') {
          let reason: string | null = null
          if (generation.status === 'failed' && job.comfy) {
            const fetchedReason = await ApiClient.getImageStudioFailure(job.id)
            reason = fetchedReason.ok ? fetchedReason.data.message ?? null : null
          } else if (generation.status === 'failed') {
            reason = generation.error_code ?? null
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

function JobCard({ job, onZoom }: { job: Job; onZoom: (path: string) => void }) {
  return (
    <div className={styles.card}>
      {job.state === 'done' && job.path ? (
        <img src={pathToFileUrl(job.path)} alt={job.label} onClick={() => onZoom(job.path!)} />
      ) : job.state === 'failed' ? (
        <div className={`${styles.placeholder} ${styles.statusBad}`}><AlertCircle size={14} /> {job.message}</div>
      ) : (
        <div className={styles.placeholder}><RefreshCw size={14} className={styles.spin} /> {job.state === 'queued' ? 'Waiting in the queue…' : 'Generating…'}</div>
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

export function LoraRows({ rows, choices, max, onChange, emptyHint, onRefresh }: {
  rows: LoraRow[]
  choices: string[]
  max: number
  onChange: (rows: LoraRow[]) => void
  emptyHint: string
  onRefresh: () => void
}) {
  const set = (index: number, patch: Partial<LoraRow>) => onChange(rows.map((row, i) => (i === index ? { ...row, ...patch } : row)))
  return (
    <section className={styles.field}>
      <div className={styles.row}>
        <span className={`${styles.label} ${styles.grow}`}>LoRAs</span>
        <button type="button" className={styles.iconButton} aria-label="Refresh LoRA list" title="Refresh lists" onClick={onRefresh}><RefreshCw size={12} /></button>
      </div>
      {rows.map((row, index) => (
        <div key={index} className={styles.row}>
          <select className={`${styles.select} ${styles.grow}`} value={row.name} aria-label={`LoRA ${index + 1}`}
            onChange={(e) => set(index, { name: e.target.value })}>
            <option value="">Choose a LoRA…</option>
            {choices.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
          <input className={styles.number} type="number" min={-2} max={2} step={0.05} value={row.strength} aria-label="Strength"
            onChange={(e) => set(index, { strength: Math.max(-2, Math.min(2, Number(e.target.value) || 0)) })} />
          <button type="button" className={styles.iconButton} aria-label="Remove LoRA" onClick={() => onChange(rows.filter((_, i) => i !== index))}><X size={12} /></button>
        </div>
      ))}
      {choices.length === 0 ? <span className={styles.muted}>{emptyHint}</span> : rows.length < max ? (
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Add LoRA" leftIcon={<Plus size={14} />}
          onClick={() => onChange([...rows, { name: '', strength: 1 }])} />
      ) : null}
    </section>
  )
}

function StatusLine({ catalog, error, onRetry }: { catalog: ImageStudioCatalog | null; error: string | null; onRetry: () => void }) {
  if (error) {
    return (
      <div className={`${styles.status} ${styles.statusBad}`}>
        <AlertCircle size={14} /> <span>{error}</span>
        <Button appearance="neutral" hierarchy="secondary" size="sm" label="Try again" onClick={onRetry} />
      </div>
    )
  }
  if (catalog === null) return <div className={styles.status}><RefreshCw size={14} className={styles.spin} /> Reading your image models…</div>
  if (catalog.comfyuiReachable) {
    return (
      <div className={styles.status}>
        <CheckCircle2 size={14} className={styles.ok} /> ComfyUI ready at {catalog.comfyuiUrl}: {catalog.models.length} image model{catalog.models.length === 1 ? '' : 's'}
      </div>
    )
  }
  return (
    <div className={`${styles.status} ${styles.statusBad}`}>
      <AlertCircle size={14} />
      <span>{catalog.comfyuiError ?? 'ComfyUI is not reachable.'} Z-Image Turbo still works.</span>
      <Button appearance="neutral" hierarchy="secondary" size="sm" label="Check again" onClick={onRetry} />
    </div>
  )
}
