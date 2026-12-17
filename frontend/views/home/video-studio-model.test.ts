import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { addReferences, type VideoFamilyDefaults } from './video-studio-model.ts'

function family(name: VideoFamilyDefaults['family'], maxReferences: number): VideoFamilyDefaults {
  return {
    family: name, label: name, width: 832, height: 480, fps: 24, durationSeconds: 5, maxSeconds: 10, steps: 8, cfg: 1,
    fastAvailable: true, fastSteps: 8, startFrame: 'none', references: 'required', usesNegativePrompt: true,
    hasAudio: true, maxReferences,
  }
}

const paths = ['/a.png', '/b.png', '/c.png', '/d.png', '/e.png', '/f.png']

describe('addReferences', () => {
  // Bug: the page caps every model at 3, so LTX multi-subject reference cannot get its 4th and 5th subject.
  it('lets LTX multi-subject reference take 5 references', () => {
    assert.deepEqual(addReferences([], paths, family('ltx25-msr', 5)), paths.slice(0, 5))
  })

  // Bug: raising the cap for MSR lets H3 take more than the 3 it can use.
  it('keeps H3 at 3 references', () => {
    assert.deepEqual(addReferences(['/a.png'], paths, family('h3', 3)), ['/a.png', '/b.png', '/c.png'])
  })
})
