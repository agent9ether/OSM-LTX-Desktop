/**
 * OSM: runs video editor commands sent through the backend's editor bridge (the MCP server's editor
 * tools). Mounted once inside ProjectProvider; renders nothing.
 *
 * It long-polls the backend for a command, runs it (editor-bridge-commands.ts), and posts the result back.
 */
import { useEffect, useRef } from 'react'

import { useProjects } from '../../contexts/ProjectContext'
import { ApiClient } from '../../lib/api-client'
import { logger } from '../../lib/logger'
import { EditorBridgeError } from './editor-bridge-ops'
import { runEditorCommand } from './editor-bridge-commands'
import { StoryboardError } from '../storyboard/storyboard-model'

const POLL_WAIT_SECONDS = 25
const RETRY_DELAY_MS = 3000

type JsonObject = Record<string, unknown>

function errorMessage(error: unknown): string {
  if (error instanceof EditorBridgeError || error instanceof StoryboardError) return error.message
  logger.error(`Editor bridge command failed: ${error}`)
  return `The editor failed: ${error instanceof Error ? error.message : String(error)}`
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

export function EditorBridgeRunner() {
  const projects = useProjects()
  const projectsRef = useRef(projects)
  projectsRef.current = projects

  useEffect(() => {
    let stopped = false
    const loop = async () => {
      while (!stopped) {
        const polled = await ApiClient.editorBridgePoll({ wait_seconds: POLL_WAIT_SECONDS }).catch(() => null)
        if (stopped) return
        if (!polled?.ok) {
          await sleep(RETRY_DELAY_MS)
          continue
        }
        const command = polled.data.command
        if (!command) continue
        let body: { ok: boolean; result: JsonObject; error: string | null }
        try {
          const result = await runEditorCommand(projectsRef.current, command.op, command.args as JsonObject)
          body = { ok: true, result, error: null }
        } catch (error) {
          body = { ok: false, result: {}, error: errorMessage(error) }
        }
        await ApiClient.editorBridgeResult(command.id, body as never).catch((error: unknown) => {
          logger.warn(`Could not send editor bridge result: ${String(error)}`)
        })
      }
    }
    void loop()
    return () => {
      stopped = true
    }
  }, [])

  return null
}
