/**
 * OSM: Character Swap. The main person of a video becomes a character from a photo; the scene,
 * camera, motion and sound stay. It runs on the user's local OpenJutsu app (ComfyUI + MiniMax H3)
 * through OSM's generation queue (backend services/openjutsu).
 */
import { useCallback, useEffect, useMemo, useState } from 'react'
import { AlertCircle, CheckCircle2, Film, ImageIcon, RefreshCw, UserRound } from 'lucide-react'

import { Button } from '@/ds/Button/Button'
import { ApiClient } from '../../lib/api-client'
import { pathToFileUrl } from '../../lib/file-url'
import { readProject, readProjectIds } from '../../lib/project-storage'
import { mainImage } from '../ingredients/ingredients-model'
import {
  CHARACTER_SWAP_RESOLUTIONS,
  type CharacterSwapResolution,
  characterSwapFailureText,
  swapPartError,
} from './character-swap-model'
import styles from './CharacterSwapPage.module.scss'

type Status = { reachable: boolean; url: string; error: string | null } | null
type Run =
  | { state: 'queued' | 'running'; id: string; progress: number | null }
  | { state: 'done'; id: string; path: string }
  | { state: 'failed'; id: string | null; message: string }

type CharacterChoice = { path: string; label: string }

const POLL_MS = 3000
const VIDEO_FILTERS = [{ name: 'Video', extensions: ['mp4', 'mov', 'mkv', 'webm', 'avi'] }]
const IMAGE_FILTERS = [{ name: 'Image', extensions: ['png', 'jpg', 'jpeg', 'webp'] }]

/** Character ingredients of every project, with their main image. */
function ingredientCharacters(): CharacterChoice[] {
  const choices: CharacterChoice[] = []
  for (const projectId of readProjectIds()) {
    const project = readProject(projectId)
    for (const ingredient of project?.ingredients ?? []) {
      const image = ingredient.type === 'character' ? mainImage(ingredient) : null
      if (image) choices.push({ path: image.path, label: `${ingredient.name} (${project?.name ?? 'project'})` })
    }
  }
  return choices
}

async function pickFile(title: string, filters: { name: string; extensions: string[] }[]): Promise<string | null> {
  const paths = await window.electronAPI.showOpenFileDialog({ title, filters, properties: ['openFile'] })
  return paths?.[0] ?? null
}

async function assetIdFor(path: string): Promise<string> {
  const imported = await ApiClient.ingestAsset({ path })
  if (!imported.ok) throw new Error(`Could not use ${path.split(/[\\/]/).pop()}: ${imported.error.message}`)
  return imported.data.id
}

export function CharacterSwapScreen() {
  const [status, setStatus] = useState<Status>(null)
  const [videoPath, setVideoPath] = useState<string | null>(null)
  const [characterPath, setCharacterPath] = useState<string | null>(null)
  const [role, setRole] = useState('')
  const [resolution, setResolution] = useState<CharacterSwapResolution>('736p')
  const [whole, setWhole] = useState(true)
  const [start, setStart] = useState(0)
  const [length, setLength] = useState(6)
  const [keepLipSync, setKeepLipSync] = useState(true)
  const [run, setRun] = useState<Run | null>(null)
  const [busy, setBusy] = useState(false)
  const characters = useMemo(ingredientCharacters, [])

  const checkStatus = useCallback(async () => {
    setStatus(null)
    const result = await ApiClient.getOpenJutsuStatus()
    setStatus(result.ok
      ? { reachable: result.data.reachable, url: result.data.url, error: result.data.error ?? null }
      : { reachable: false, url: '', error: result.error.message })
  }, [])

  useEffect(() => { void checkStatus() }, [checkStatus])

  // Follow the queued swap until it ends.
  const runId = run && (run.state === 'queued' || run.state === 'running') ? run.id : null
  useEffect(() => {
    if (!runId) return
    let stopped = false
    const check = async () => {
      const fetched = await ApiClient.getGeneration(runId)
      if (stopped || !fetched.ok) return
      const generation = fetched.data
      if (generation.status === 'succeeded') {
        const output = generation.outputs.find((candidate) => candidate.media_kind === 'video')
        setRun(output ? { state: 'done', id: runId, path: output.path } : { state: 'failed', id: runId, message: 'The swap produced no video.' })
      } else if (generation.status === 'failed' || generation.status === 'cancelled') {
        const reason = generation.status === 'failed' ? await ApiClient.getCharacterSwapFailure(runId) : null
        if (stopped) return
        setRun({ state: 'failed', id: runId, message: characterSwapFailureText(generation.status, reason?.ok ? reason.data.message ?? null : null) })
      } else if (generation.status === 'queued') {
        setRun({ state: 'queued', id: runId, progress: null })
      } else {
        // The running job holds the shared progress slot; it reports there.
        const live = await ApiClient.getGenerationProgress()
        if (stopped) return
        const progress = live.ok && live.data.id === runId ? live.data.progress : null
        setRun({ state: 'running', id: runId, progress })
      }
    }
    const timer = setInterval(() => void check(), POLL_MS)
    void check()
    return () => { stopped = true; clearInterval(timer) }
  }, [runId])

  const partError = whole ? null : swapPartError(start, length)
  const canStart = !busy && !runId && videoPath !== null && characterPath !== null && partError === null && status?.reachable === true

  const start_ = async () => {
    if (!videoPath || !characterPath) return
    setBusy(true)
    try {
      const [video, character] = [await assetIdFor(videoPath), await assetIdFor(characterPath)]
      const created = await ApiClient.createCharacterSwap({
        contract_version: 1,
        inputs: { video: { assetId: video }, character: { assetId: character } },
        params: { role, resolution, keepLipSync, startSeconds: whole ? 0 : start, lengthSeconds: whole ? 0 : length },
      })
      if (!created.ok) throw new Error(created.error.message)
      setRun({ state: 'queued', id: created.data.id, progress: null })
    } catch (error) {
      setRun({ state: 'failed', id: null, message: error instanceof Error ? error.message : String(error) })
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className={styles.root}>
      <div className={styles.form}>
        <StatusLine status={status} onRetry={() => void checkStatus()} />

        <section className={styles.field}>
          <span className={styles.label}>Source video</span>
          <div className={styles.pickRow}>
            <Button appearance="neutral" hierarchy="secondary" size="sm" label={videoPath ? 'Change video' : 'Choose video'} leftIcon={<Film size={14} />}
              onClick={() => void pickFile('Choose the source video', VIDEO_FILTERS).then((path) => path && setVideoPath(path))} />
            <span className={styles.fileName}>{videoPath ? videoPath.split(/[\\/]/).pop() : 'No video yet'}</span>
          </div>
        </section>

        <section className={styles.field}>
          <span className={styles.label}>Character photo</span>
          <div className={styles.pickRow}>
            <Button appearance="neutral" hierarchy="secondary" size="sm" label="Choose photo" leftIcon={<ImageIcon size={14} />}
              onClick={() => void pickFile('Choose the character photo', IMAGE_FILTERS).then((path) => path && setCharacterPath(path))} />
            {characters.length > 0 ? (
              <select className={styles.select} value="" aria-label="Use a character ingredient"
                onChange={(event) => { if (event.target.value) setCharacterPath(event.target.value) }}>
                <option value="">From Ingredients…</option>
                {characters.map((choice) => <option key={choice.path} value={choice.path}>{choice.label}</option>)}
              </select>
            ) : null}
          </div>
          {characterPath ? <img className={styles.character} src={pathToFileUrl(characterPath)} alt="Character" /> : null}
        </section>

        <section className={styles.field}>
          <label className={styles.label} htmlFor="swap-role">Who they are (optional)</label>
          <input id="swap-role" className={styles.input} maxLength={200} value={role} placeholder="e.g. a lioness in a purple fur coat"
            onChange={(event) => setRole(event.target.value)} />
        </section>

        <section className={styles.field}>
          <span className={styles.label}>Part of the video</span>
          <div className={styles.pickRow}>
            <label className={styles.check}><input type="radio" checked={whole} onChange={() => setWhole(true)} /> Whole video</label>
            <label className={styles.check}><input type="radio" checked={!whole} onChange={() => setWhole(false)} /> A part</label>
          </div>
          {!whole ? (
            <div className={styles.pickRow}>
              <label className={styles.check}>Start (s) <input className={styles.number} type="number" min={0} step={0.5} value={start}
                onChange={(event) => setStart(Number(event.target.value))} /></label>
              <label className={styles.check}>Length (s) <input className={styles.number} type="number" min={2} step={0.5} value={length}
                onChange={(event) => setLength(Number(event.target.value))} /></label>
            </div>
          ) : null}
          {partError ? <span className={styles.error}>{partError}</span> : null}
        </section>

        <section className={styles.field}>
          <label className={styles.label} htmlFor="swap-resolution">Resolution</label>
          <select id="swap-resolution" className={styles.select} value={resolution}
            onChange={(event) => setResolution(event.target.value as CharacterSwapResolution)}>
            {CHARACTER_SWAP_RESOLUTIONS.map((value) => <option key={value} value={value}>{value}</option>)}
          </select>
          <label className={styles.check}>
            <input type="checkbox" checked={keepLipSync} onChange={(event) => setKeepLipSync(event.target.checked)} /> Follow the mouth movement (lip sync)
          </label>
        </section>

        <Button appearance="brand" hierarchy="primary" size="md" label={busy ? 'Sending…' : 'Swap character'} leftIcon={<UserRound size={16} />}
          disabled={!canStart} onClick={() => void start_()} />
        <span className={styles.muted}>
          A 6 s clip takes about 6–13 minutes at 480p, longer at higher sizes. OSM frees its GPU memory first, and its own
          generations wait in the queue until the swap ends.
        </span>
      </div>

      <div className={styles.preview}>
        <RunView run={run} videoPath={videoPath} />
      </div>
    </div>
  )
}

function StatusLine({ status, onRetry }: { status: Status; onRetry: () => void }) {
  if (status === null) return <div className={styles.status}><RefreshCw size={14} className={styles.spin} /> Checking OpenJutsu…</div>
  if (status.reachable) {
    return <div className={styles.status}><CheckCircle2 size={14} className={styles.ok} /> OpenJutsu is ready at {status.url}</div>
  }
  return (
    <div className={`${styles.status} ${styles.statusBad}`}>
      <AlertCircle size={14} />
      <span>{status.error ?? 'OpenJutsu is not reachable.'} Start OpenJutsu (start_openjutsu.bat), or set its address in Settings.</span>
      <Button appearance="neutral" hierarchy="secondary" size="sm" label="Check again" onClick={onRetry} />
    </div>
  )
}

function RunView({ run, videoPath }: { run: Run | null; videoPath: string | null }) {
  if (run?.state === 'done') {
    return (
      <>
        <span className={styles.label}>Result</span>
        <video className={styles.video} src={pathToFileUrl(run.path)} controls autoPlay loop />
        <span className={styles.muted}>Saved with your generations: {run.path}</span>
      </>
    )
  }
  if (run?.state === 'failed') {
    return <div className={`${styles.status} ${styles.statusBad}`}><AlertCircle size={14} /> {run.message}</div>
  }
  return (
    <>
      {run ? (
        <div className={styles.status}>
          <RefreshCw size={14} className={styles.spin} />
          {run.state === 'queued' ? 'Waiting in the queue…' : `Swapping${run.progress !== null ? ` (${run.progress}%)` : '…'}`}
        </div>
      ) : null}
      {videoPath ? <video className={styles.video} src={pathToFileUrl(videoPath)} controls muted /> : (
        <div className={styles.empty}>Choose a video and a character photo. The main person in the video becomes your character.</div>
      )}
    </>
  )
}
