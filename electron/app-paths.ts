import { app } from 'electron'
import path from 'path'
import os from 'os'

export const APP_FOLDER_NAME = 'OSMDesktop'

/** Absolute folder that replaces the default data folder (settings, models, logs, Python).
 * A junction from the default folder to another drive does not work: Chromium refuses its
 * single-instance lock through it (Windows error 649), so the app quits at launch. */
export const DATA_DIR_ENV = 'OSM_DESKTOP_DATA_DIR'

function resolveUserDataPath(): string {
  const override = process.env[DATA_DIR_ENV]?.trim()
  if (override && path.isAbsolute(override)) {
    return path.resolve(override)
  }
  if (process.platform === 'win32') {
    const localAppData = process.env.LOCALAPPDATA
      || path.join(os.homedir(), 'AppData', 'Local')
    return path.join(localAppData, APP_FOLDER_NAME)
  }
  if (process.platform === 'darwin') {
    return path.join(
      os.homedir(),
      'Library',
      'Application Support',
      APP_FOLDER_NAME,
    )
  }
  const xdgData = process.env.XDG_DATA_HOME || path.join(os.homedir(), '.local', 'share')
  return path.join(xdgData, APP_FOLDER_NAME)
}

app.setPath('userData', resolveUserDataPath())

export function getAppDataDir(): string {
  return app.getPath('userData')
}

export function getLogDir(): string {
  return path.join(app.getPath('userData'), 'logs')
}
