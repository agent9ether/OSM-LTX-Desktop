/**
 * OSM: pick the video model storyboard scenes render with: OSM's own LTX (null) or a ComfyUI
 * video model (Wan, H3) from the Videos page catalog.
 */
import { useEffect, useState } from 'react'

import { ApiClient } from '../../lib/api-client'
import type { ComfyVideoChoice } from '../../types/project-model'
import { type VideoStudioCatalog, videoModelKey } from '../home/video-studio-model'

let catalogRequest: Promise<VideoStudioCatalog | null> | null = null

/** The ComfyUI video catalog, read once per app session (Refresh on the Videos page reads it again). */
function loadCatalog(): Promise<VideoStudioCatalog | null> {
  catalogRequest ??= ApiClient.getVideoStudioCatalog().then((result) => {
    if (!result.ok || !result.data.comfyuiReachable) {
      catalogRequest = null
      return result.ok ? result.data : null
    }
    return result.data
  })
  return catalogRequest
}

function keyOf(choice: ComfyVideoChoice): string {
  return `${choice.source}:${choice.name}`
}

export function VideoModelSelect({ value, onChange, emptyLabel, className, ariaLabel }: {
  value: ComfyVideoChoice | null
  onChange: (choice: ComfyVideoChoice | null) => void
  // The option for "no ComfyUI model": OSM's LTX, or the storyboard's choice for a scene.
  emptyLabel: string
  className?: string
  ariaLabel: string
}) {
  const [catalog, setCatalog] = useState<VideoStudioCatalog | null>(null)
  useEffect(() => {
    let live = true
    void loadCatalog().then((loaded) => { if (live) setCatalog(loaded) })
    return () => { live = false }
  }, [])

  const known = catalog?.models.some((entry) => videoModelKey(entry) === (value ? keyOf(value) : '')) ?? false
  return (
    <select className={className} aria-label={ariaLabel} value={value ? keyOf(value) : ''}
      onChange={(event) => {
        if (!event.target.value) { onChange(null); return }
        const entry = catalog?.models.find((candidate) => videoModelKey(candidate) === event.target.value)
        if (entry) onChange({ name: entry.name, family: entry.family, source: entry.source, label: entry.label, fast: true })
      }}>
      <option value="">{emptyLabel}</option>
      {value && !known ? <option value={keyOf(value)}>{value.label}{catalog ? ' (not in ComfyUI now)' : ''}</option> : null}
      {catalog?.families.map((family) => {
        const models = catalog.models.filter((entry) => entry.family === family.family)
        return models.length > 0 ? (
          <optgroup key={family.family} label={`${family.label} (ComfyUI)`}>
            {models.map((entry) => <option key={videoModelKey(entry)} value={videoModelKey(entry)}>{entry.label}</option>)}
          </optgroup>
        ) : null
      })}
    </select>
  )
}
