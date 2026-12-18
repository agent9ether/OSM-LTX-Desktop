/** OSM: the assistant window's limits (see AssistantLimitsPanel.tsx). Pure, so it is testable. */

import type { components } from '../../../generated/backend-openapi'

export type AssistantLimits = components['schemas']['AssistantLimitsResponse']
export type AssistantLimitsRequest = components['schemas']['AssistantLimitsRequest']
export type LimitKey = keyof AssistantLimits['effective']

export const LIMIT_FIELDS: { key: LimitKey; label: string; unit: string; min: number; max: number }[] = [
  { key: 'reply_tokens', label: 'Reply length', unit: 'tokens per step, thinking included', min: 1024, max: 32768 },
  { key: 'history_kb', label: 'History size', unit: 'KB sent to the model', min: 16, max: 512 },
  { key: 'model_requests', label: 'Model steps', unit: 'per request', min: 1, max: 64 },
  { key: 'tool_calls', label: 'Tool calls', unit: 'per request', min: 1, max: 96 },
  { key: 'jobs', label: 'Jobs', unit: 'per request', min: 1, max: 40 },
]

export type LimitRow = (typeof LIMIT_FIELDS)[number] & { value: number; defaultValue: number; changed: boolean }

/** Each limit with the value in effect, its default, and whether the user changed it. */
export function limitRows(limits: AssistantLimits): LimitRow[] {
  return LIMIT_FIELDS.map((field) => ({
    ...field,
    value: limits.effective[field.key],
    defaultValue: limits.defaults[field.key],
    changed: limits.overrides[field.key] != null,
  }))
}

/** The request for the typed values: blank means the default. Out-of-range values are clamped. */
export function limitsRequest(
  typed: Partial<Record<LimitKey, string>>,
  switches: { autoCompact: boolean; steer: boolean },
): AssistantLimitsRequest {
  const request: AssistantLimitsRequest = { auto_compact: switches.autoCompact, steer: switches.steer }
  for (const field of LIMIT_FIELDS) {
    const text = typed[field.key]?.trim() ?? ''
    if (text === '') continue
    const value = Math.round(Number(text))
    if (!Number.isFinite(value)) continue
    request[field.key] = Math.min(field.max, Math.max(field.min, value))
  }
  return request
}
