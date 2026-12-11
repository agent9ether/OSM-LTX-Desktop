import type { CSSProperties } from 'react'

import styles from './EndpageLockup.module.scss'

/** How long the lockup takes to build in; after this it is a static hold. */
export const ENDPAGE_SETTLED_MS = 1400

type EndpageLockupProps = {
  /** Show the finished lockup without animating in (the install screen). */
  still?: boolean
  /** Hold the first frame until the caller is ready, so picture and soundtrack start together. */
  paused?: boolean
  className?: string
  style?: CSSProperties
}

/**
 * The OSM Desktop wordmark: "OSM" over "Open Source Media — Desktop", built
 * in with CSS animation (see EndpageLockup.module.scss).
 */
export function EndpageLockup({ still = false, paused = false, className, style }: EndpageLockupProps) {
  const stageClass = [
    styles.stage,
    still ? styles.still : '',
    !still && paused ? styles.paused : '',
    className ?? '',
  ]
    .filter(Boolean)
    .join(' ')

  return (
    <div className={stageClass} style={style} aria-hidden>
      <div className={styles.lockup}>
        <span className={styles.words}>
          <span className={styles.osm}>OSM</span>
          <span className={styles.desktop}>Open Source Media — Desktop</span>
        </span>
      </div>
    </div>
  )
}
