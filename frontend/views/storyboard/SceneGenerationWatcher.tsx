/**
 * OSM: attaches finished storyboard generations to their scenes, wherever the user is in the app.
 * Mounted once inside ProjectProvider; renders nothing.
 */
import { useEffect, useRef } from 'react'

import { useProjects } from '../../contexts/ProjectContext'
import { logger } from '../../lib/logger'
import { collectFinishedScenes } from './scene-generation'

const CHECK_EVERY_MS = 3000

export function SceneGenerationWatcher() {
  const projects = useProjects()
  const projectsRef = useRef(projects)
  projectsRef.current = projects

  useEffect(() => {
    let running = false
    const timer = setInterval(() => {
      if (running) return
      running = true
      collectFinishedScenes({ setProject: (id, project) => projectsRef.current.setProject(id, project) })
        .catch((error: unknown) => logger.warn(`Storyboard: could not check scene generations: ${String(error)}`))
        .finally(() => { running = false })
    }, CHECK_EVERY_MS)
    return () => clearInterval(timer)
  }, [])

  return null
}
