import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { flattenTimeline, type ExportClip } from './timeline.ts'
import { dissolveAudioPlan, sourceGainAt } from './transitions.ts'
import { buildVideoFilterGraph } from './video-filter.ts'

const T = (type: string, duration = 0.5) => ({ type, duration })

function clip(over: Partial<ExportClip>): ExportClip {
  return {
    path: 'C:/media/a.mp4', type: 'video', startTime: 0, duration: 3, trimStart: 0,
    speed: 1, reversed: false, flipH: false, flipV: false, opacity: 100, trackIndex: 0,
    muted: false, volume: 1, ...over,
  }
}

function graph(clips: ExportClip[]): string[] {
  const { filterScript } = buildVideoFilterGraph(flattenTimeline(clips), { width: 640, height: 360, fps: 24 })
  return filterScript.split(';\n')
}

/** The filter chain that produces `[label]`. */
function chainFor(lines: string[], label: string): string {
  const line = lines.find(l => l.endsWith(`[${label}]`))
  assert.ok(line, `no chain ends in [${label}]:\n${lines.join('\n')}`)
  return line
}

describe('export transitions filter graph', () => {
  it('dissolve is not dropped to a hard cut: A cross-fades into B from its handle over A\'s last 0.5 s', () => {
    const lines = graph([
      clip({ path: 'C:/media/a.mp4', startTime: 0, duration: 3, transitionOut: T('dissolve') }),
      clip({ path: 'C:/media/b.mp4', startTime: 3, duration: 3, trimStart: 1, transitionIn: T('dissolve') }),
    ])
    assert.ok(lines.includes('[s0][s1]xfade=transition=fade:duration=0.500000:offset=2.500000[x1]'), lines.join('\n'))
    assert.match(chainFor(lines, 's1'), /trim=start=0\.500000:end=4\.000000/)
    assert.doesNotMatch(chainFor(lines, 's1'), /tpad/)
    // the pair is one unit, so the film keeps its 6 s length
    assert.ok(lines.includes('[x1]concat=n=1:v=1:a=0[concatraw]'), lines.join('\n'))
  })

  it('dissolve into a clip without a handle holds its first frame instead of reading before the source start', () => {
    const lines = graph([
      clip({ path: 'C:/media/a.mp4', startTime: 0, duration: 3, transitionOut: T('dissolve') }),
      clip({ path: 'C:/media/b.mp4', startTime: 3, duration: 3, trimStart: 0, transitionIn: T('dissolve') }),
    ])
    const b = chainFor(lines, 's1')
    assert.match(b, /trim=start=0\.000000:end=3\.000000/)
    assert.match(b, /tpad=start_duration=0\.500000:start_mode=clone/)
  })

  it('fade in from black on the first clip is missing or uses the wrong colour or length', () => {
    const lines = graph([
      clip({ startTime: 0, duration: 3, transitionIn: T('fade-to-black') }),
      clip({ path: 'C:/media/b.mp4', startTime: 3, duration: 3, transitionIn: T('fade-to-white', 0.75) }),
    ])
    assert.match(chainFor(lines, 's0'), /,fade=t=in:st=0:d=0\.500000:color=black\[s0\]$/)
    assert.match(chainFor(lines, 's1'), /,fade=t=in:st=0:d=0\.750000:color=white\[s1\]$/)
  })

  it('fade out at the end starts at the clip\'s last 0.5 s, counting a dissolve pre-roll', () => {
    const lines = graph([
      clip({ path: 'C:/media/a.mp4', startTime: 0, duration: 3, transitionOut: T('dissolve') }),
      clip({ path: 'C:/media/b.mp4', startTime: 3, duration: 3, trimStart: 1, transitionIn: T('dissolve'), transitionOut: T('fade-to-black') }),
    ])
    // B's stream is 0.5 s pre-roll + 3 s, so its fade starts 3.0 s into the stream (6 s - 0.5 s on the timeline)
    assert.match(chainFor(lines, 's1'), /,fade=t=out:st=3\.000000:d=0\.500000:color=black\[s1\]$/)

    const single = graph([clip({ startTime: 0, duration: 3, transitionOut: T('fade-to-black') })])
    assert.match(chainFor(single, 's0'), /,fade=t=out:st=2\.500000:d=0\.500000:color=black\[s0\]$/)
  })

  it('clips on different tracks, or with a gap between them, are not dissolved together', () => {
    for (const b of [
      clip({ path: 'C:/media/b.mp4', startTime: 3, trackIndex: 1, transitionIn: T('dissolve') }),
      clip({ path: 'C:/media/b.mp4', startTime: 3.1, transitionIn: T('dissolve') }),
    ]) {
      const a = clip({ startTime: 0, duration: 3, transitionOut: T('dissolve') })
      const lines = graph([a, b])
      assert.ok(!lines.some(l => l.includes('xfade')), lines.join('\n'))
      // audio pairs the original clips, where no gap segment separates them
      assert.equal(dissolveAudioPlan([a, b]).size, 0)
    }
  })

  it('wipes run the way the preview shows them, not by ffmpeg\'s opposite naming', () => {
    const lines = graph([
      clip({ startTime: 0, duration: 3, transitionOut: T('wipe-left', 1) }),
      clip({ path: 'C:/media/b.mp4', startTime: 3, duration: 3, transitionIn: T('wipe-up', 1) }),
    ])
    // preview wipe-left hides A from the left edge; wipe-up reveals B from the top
    assert.ok(lines.includes('[s0][wbo0]xfade=transition=wiperight:duration=1.000000:offset=2.000000[wo0]'), lines.join('\n'))
    assert.ok(lines.includes('[wbi1][s1]xfade=transition=wipedown:duration=1.000000:offset=0[wi1]'), lines.join('\n'))
  })
})

describe('export dissolve audio', () => {
  it('outgoing sound ramps out and incoming sound ramps in from its handle across the dissolve', () => {
    const a = clip({ startTime: 0, duration: 3, transitionOut: T('dissolve') })
    const b = clip({ path: 'C:/media/b.mp4', startTime: 3, duration: 3, trimStart: 1, transitionIn: T('dissolve') })
    const plan = dissolveAudioPlan([a, b])
    assert.deepEqual(plan.get(a), { preRoll: 0, rampIn: 0, rampOut: 0.5 })
    assert.deepEqual(plan.get(b), { preRoll: 0.5, rampIn: 0.5, rampOut: 0 })

    // the same ramps the mixer builds: A out over 2.5-3.0 s, B in over 2.5-3.0 s
    const aGain = { rampInStart: 0, rampInEnd: 0, rampOutStart: 2.5, rampOutEnd: 3 }
    const bGain = { rampInStart: 2.5, rampInEnd: 3, rampOutStart: 6, rampOutEnd: 6 }
    assert.equal(sourceGainAt(aGain, 2.75), 0.5)
    assert.equal(sourceGainAt(bGain, 2.75), 0.5)
    assert.equal(sourceGainAt(aGain, 2), 1)
    assert.equal(sourceGainAt(bGain, 4), 1)
  })
})
