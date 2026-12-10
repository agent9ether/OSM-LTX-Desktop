import type { FlatSegment } from './timeline.ts'
import { dissolveDuration, fadeColor, XFADE_WIPE } from './transitions.ts'

export interface ExportSubtitle {
  text: string; startTime: number; endTime: number;
  style: { fontSize: number; fontFamily: string; fontWeight: string; color: string; backgroundColor: string; position: string; italic: boolean };
}

/**
 * Build the ffmpeg filter_complex script and input arguments for the video-only pass.
 * Pure string building — zero I/O.
 */
export function buildVideoFilterGraph(
  segments: FlatSegment[],
  opts: {
    width: number; height: number; fps: number;
    letterbox?: { ratio: number; color: string; opacity: number };
    subtitles?: ExportSubtitle[];
  },
): { inputs: string[]; filterScript: string } {
  const { width, height, fps, letterbox, subtitles } = opts
  const inputs: string[] = []
  const filterParts: string[] = []
  let idx = 0
  const f6 = (n: number) => n.toFixed(6)

  // dissolveInto[i] > 0: segment i dissolves into segment i + 1 over that many seconds
  const dissolveInto = segments.map((seg, i) => (i + 1 < segments.length ? dissolveDuration(seg, segments[i + 1]) : 0))

  // Labels to concat; a run of segments joined by dissolves becomes one xfade chain
  const units: string[] = []
  let chainLabel = ''
  let chainElapsed = 0

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i]
    const preRoll = i > 0 ? dissolveInto[i - 1] : 0
    const length = seg.duration + preRoll
    const tIn = seg.transitionIn
    const tOut = seg.transitionOut
    const wipeIn = XFADE_WIPE[tIn.type] ? Math.min(tIn.duration, seg.duration) : 0
    const wipeOut = XFADE_WIPE[tOut.type] ? Math.min(tOut.duration, seg.duration) : 0
    // xfade needs both inputs at the same frame rate, so its inputs get fps here as well as after concat
    const needsFps = preRoll > 0 || dissolveInto[i] > 0 || wipeIn > 0 || wipeOut > 0
    let chain: string

    if (seg.type === 'gap') {
      // Gap: generate black frames at target fps (synthetic input)
      inputs.push('-f', 'lavfi', '-i', `color=c=black:s=${width}x${height}:r=${fps}:d=${f6(seg.duration)}`)
      chain = `[${idx}:v]setsar=1`
      idx++
    } else if (seg.type === 'image') {
      // Image: loop for exact duration (plus any dissolve pre-roll), use target fps for frame generation
      inputs.push('-loop', '1', '-framerate', String(fps), '-t', f6(length), '-i', seg.filePath)
      chain = `[${idx}:v]`
      if (needsFps) chain += `fps=${fps},`
      chain += `scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:-1:-1:color=black,setsar=1`
      if (seg.flipH) chain += ',hflip'
      if (seg.flipV) chain += ',vflip'
      idx++
    } else {
      // Video: trim -> speed -> scale, NO per-segment fps conversion unless xfade needs it
      // (fps is applied ONCE after concat to avoid per-segment duration quantization)
      // A dissolve shows the incoming clip early: from its handle when there is one, else held on its first frame.
      const handle = seg.reversed ? 0 : Math.min(preRoll, seg.trimStart / seg.speed)
      const hold = preRoll - handle
      const trimStart = seg.trimStart - handle * seg.speed
      const trimEnd = seg.trimStart + seg.duration * seg.speed
      inputs.push('-i', seg.filePath)
      chain = `[${idx}:v]trim=start=${f6(trimStart)}:end=${f6(trimEnd)},setpts=PTS-STARTPTS`
      if (seg.speed !== 1) chain += `,setpts=PTS/${f6(seg.speed)}`
      if (seg.reversed) chain += ',reverse'
      // Before scale: scale drops frame durations, and fps after it then loses the last frame
      if (needsFps) chain += `,fps=${fps}`
      chain += `,scale=${width}:${height}:force_original_aspect_ratio=decrease,pad=${width}:${height}:-1:-1:color=black,setsar=1`
      if (seg.flipH) chain += ',hflip'
      if (seg.flipV) chain += ',vflip'
      if (hold > 0) chain += `,tpad=start_duration=${f6(hold)}:start_mode=clone`
      idx++
    }

    // Fades to/from a colour on the clip's own edges
    const inColor = fadeColor(tIn.type)
    if (inColor) chain += `,fade=t=in:st=0:d=${f6(Math.min(tIn.duration, seg.duration))}:color=${inColor}`
    const outColor = fadeColor(tOut.type)
    if (outColor) {
      const d = Math.min(tOut.duration, seg.duration)
      chain += `,fade=t=out:st=${f6(length - d)}:d=${f6(d)}:color=${outColor}`
    }

    let label = `s${i}`
    filterParts.push(`${chain}[${label}]`)

    // Wipes reveal the clip from black / hide it to black
    if (wipeIn > 0) {
      filterParts.push(`color=c=black:s=${width}x${height}:r=${fps}:d=${f6(wipeIn)},setsar=1[wbi${i}]`)
      filterParts.push(`[wbi${i}][${label}]xfade=transition=${XFADE_WIPE[tIn.type]}:duration=${f6(wipeIn)}:offset=0[wi${i}]`)
      label = `wi${i}`
    }
    if (wipeOut > 0) {
      filterParts.push(`color=c=black:s=${width}x${height}:r=${fps}:d=${f6(wipeOut)},setsar=1[wbo${i}]`)
      filterParts.push(`[${label}][wbo${i}]xfade=transition=${XFADE_WIPE[tOut.type]}:duration=${f6(wipeOut)}:offset=${f6(length - wipeOut)}[wo${i}]`)
      label = `wo${i}`
    }

    if (preRoll > 0) {
      // Dissolve: overlap the end of the chain so far with this segment's pre-roll
      const joined = `x${i}`
      filterParts.push(`[${chainLabel}][${label}]xfade=transition=fade:duration=${f6(preRoll)}:offset=${f6(chainElapsed - preRoll)}[${joined}]`)
      chainLabel = joined
      chainElapsed += seg.duration
    } else {
      chainLabel = label
      chainElapsed = seg.duration
    }
    if (dissolveInto[i] === 0) units.push(chainLabel)
  }

  const concatInputs = units.map(label => `[${label}]`).join('')

  // Concat all segments, then apply fps ONCE to the entire output.
  // This is how real NLEs work: frame rate conversion happens globally,
  // not per-clip, so per-segment duration quantization doesn't accumulate.
  let lastLabel = 'fpsout'
  filterParts.push(`${concatInputs}concat=n=${units.length}:v=1:a=0[concatraw]`)
  filterParts.push(`[concatraw]fps=${fps}[${lastLabel}]`)

  // Letterbox overlay (drawbox)
  if (letterbox) {
    const containerRatio = width / height
    const targetRatio = letterbox.ratio
    const hexColor = letterbox.color.replace('#', '')
    const alphaHex = Math.round(letterbox.opacity * 255).toString(16).padStart(2, '0')
    const colorStr = `0x${hexColor}${alphaHex}`
    const nextLabel = 'lbout'

    if (targetRatio >= containerRatio) {
      // Letterbox: bars on top and bottom
      const visibleH = Math.round(width / targetRatio)
      const barH = Math.round((height - visibleH) / 2)
      if (barH > 0) {
        filterParts.push(`[${lastLabel}]drawbox=x=0:y=0:w=iw:h=${barH}:c=${colorStr}:t=fill,drawbox=x=0:y=ih-${barH}:w=iw:h=${barH}:c=${colorStr}:t=fill[${nextLabel}]`)
        lastLabel = nextLabel
      }
    } else {
      // Pillarbox: bars on left and right
      const visibleW = Math.round(height * targetRatio)
      const barW = Math.round((width - visibleW) / 2)
      if (barW > 0) {
        filterParts.push(`[${lastLabel}]drawbox=x=0:y=0:w=${barW}:h=ih:c=${colorStr}:t=fill,drawbox=x=iw-${barW}:y=0:w=${barW}:h=ih:c=${colorStr}:t=fill[${nextLabel}]`)
        lastLabel = nextLabel
      }
    }
  }

  // Subtitle burn-in (drawtext)
  if (subtitles && subtitles.length > 0) {
    for (let si = 0; si < subtitles.length; si++) {
      const sub = subtitles[si]
      const nextLabel = `sub${si}`
      // Escape text for ffmpeg drawtext: replace special chars
      const escapedText = sub.text
        .replace(/\\/g, '\\\\\\\\')
        .replace(/'/g, "'\\\\\\''")
        .replace(/:/g, '\\:')
        .replace(/%/g, '%%')
        .replace(/\n/g, '\\n')

      const fontSize = Math.round(sub.style.fontSize * (height / 1080)) // scale relative to export res
      const fontColor = sub.style.color.replace('#', '0x')

      // Y position based on style.position
      let yExpr: string
      if (sub.style.position === 'top') {
        yExpr = '20'
      } else if (sub.style.position === 'center') {
        yExpr = '(h-text_h)/2'
      } else {
        yExpr = 'h-text_h-30'
      }

      // Background box
      let boxPart = ''
      if (sub.style.backgroundColor && sub.style.backgroundColor !== 'transparent') {
        const bgHex = sub.style.backgroundColor.replace('#', '')
        // Handle 8-char hex with alpha (e.g., 00000099)
        const bgColor = bgHex.length > 6 ? `0x${bgHex.slice(0, 6)}` : `0x${bgHex}`
        const bgAlpha = bgHex.length > 6 ? (parseInt(bgHex.slice(6), 16) / 255).toFixed(2) : '0.6'
        boxPart = `:box=1:boxcolor=${bgColor}@${bgAlpha}:boxborderw=8`
      }

      const dtFilter = `drawtext=text='${escapedText}':fontsize=${fontSize}:fontcolor=${fontColor}:x=(w-text_w)/2:y=${yExpr}${boxPart}:enable='between(t\\,${sub.startTime.toFixed(3)}\\,${sub.endTime.toFixed(3)})'`

      filterParts.push(`[${lastLabel}]${dtFilter}[${nextLabel}]`)
      lastLabel = nextLabel
    }
  }

  // Rename final label to outv
  if (lastLabel !== 'outv') {
    filterParts.push(`[${lastLabel}]null[outv]`)
  }

  return { inputs, filterScript: filterParts.join(';\n') }
}
