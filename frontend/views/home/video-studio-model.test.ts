import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { addReferences, keepBackground, referenceInputs, type VideoFamilyDefaults } from './video-studio-model.ts'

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

describe('background slot', () => {
  const msr = { ...family('ltx25-msr', 5), backgroundSlot: true }
  const h3 = { ...family('h3', 3), backgroundSlot: false }

  // Bug: the background image is sent as a normal reference and the background slot stays empty.
  it('sends the chosen background on its own, not among the subjects', () => {
    assert.deepEqual(referenceInputs(['/girl.png', '/room.png', '/cup.png'], '/room.png', msr),
      { subjects: ['/girl.png', '/cup.png'], background: '/room.png' })
  })

  // Bug: removing the background image leaves a stale choice that is still sent.
  it('drops the choice once that image is no longer a reference', () => {
    assert.equal(keepBackground('/room.png', ['/girl.png'], msr), null)
    assert.deepEqual(referenceInputs(['/girl.png'], '/room.png', msr), { subjects: ['/girl.png'], background: null })
  })

  // Bug: switching to a model without a background slot keeps the choice and drops that image.
  it('drops the choice on a model without a background slot, keeping the image as a subject', () => {
    assert.equal(keepBackground('/room.png', ['/girl.png', '/room.png'], h3), null)
    assert.deepEqual(referenceInputs(['/girl.png', '/room.png'], '/room.png', h3),
      { subjects: ['/girl.png', '/room.png'], background: null })
  })

  // Bug: with a background set the page still allows 5 subjects (it should be 4 + the background).
  it('keeps 5 images in all, so a background leaves room for 4 subjects', () => {
    const five = addReferences(['/a.png', '/b.png', '/c.png', '/d.png'], ['/room.png', '/f.png'], msr)
    assert.equal(five.length, 5)
    const sent = referenceInputs(five, '/room.png', msr)
    assert.equal(sent.subjects.length, 4)
    assert.equal(sent.background, '/room.png')
  })
})
