/**
 * OSM: the "server" assistant: an OpenAI-compatible server such as LM Studio, here or on another PC.
 * Builds the selection request Settings sends, so the address and provider cannot be mixed up.
 */
import type { ApiRequestBodyOf } from './api-client'

export type AssistantProviderChoice = 'gemini' | 'local' | 'server'

export type AssistantServerChoice = {
  url: string
  model: string
  /** undefined keeps the saved key; '' removes it. */
  apiKey?: string
}

type SelectionRequest = ApiRequestBodyOf<'setAssistantSelection'>

/** `127.0.0.1:1234` → `http://127.0.0.1:1234/v1`. A path the user typed is kept as it is. */
export function normalizeAssistantServerUrl(input: string): string {
  let url = input.trim().replace(/\/+$/, '')
  if (!url) return ''
  if (!/^[a-z][a-z0-9+.-]*:\/\//i.test(url)) url = `http://${url}`
  try {
    const parsed = new URL(url)
    if (parsed.pathname === '' || parsed.pathname === '/') url = `${url}/v1`
  } catch {
    // Leave it: the backend refuses an address it cannot use, with a message.
  }
  return url
}

export function assistantSelectionRequest(
  provider: AssistantProviderChoice,
  localModel?: SelectionRequest['local_model'],
  server?: AssistantServerChoice,
): SelectionRequest {
  const request: SelectionRequest = { provider, local_model: localModel ?? null }
  if (server) {
    request.server_url = normalizeAssistantServerUrl(server.url)
    request.server_model = server.model.trim()
    if (server.apiKey !== undefined) request.server_api_key = server.apiKey.trim()
  }
  return request
}
