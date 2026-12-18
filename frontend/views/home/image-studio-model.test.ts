import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { batchSeeds, imageSampling, snapSide, type FamilyDefaults } from './image-studio-model.ts'

describe('snapSide', () => {
  it('rounds a typed side to the nearest multiple of 16', () => {
    assert.equal(snapSide(1010), 1008)
    assert.equal(snapSide(1020), 1024)
  })

  it('keeps a side between 256 and 2048', () => {
    assert.equal(snapSide(100), 256)
    assert.equal(snapSide(5000), 2048)
    assert.equal(snapSide(Number.NaN), 1024)
  })
})

describe('batchSeeds', () => {
  it('gives each image of a fixed-seed batch its own seed, counting up', () => {
    assert.deepEqual(batchSeeds(42, 3), [42, 43, 44])
  })

  it('wraps past the largest seed instead of going over it', () => {
    assert.deepEqual(batchSeeds(0xffff_ffff, 2), [0xffff_ffff, 0])
  })

  it('leaves every image random without a seed', () => {
    assert.deepEqual(batchSeeds(null, 2), [null, null])
  })
})

describe('imageSampling', () => {
  const qwen21 = (fastAvailable: boolean): FamilyDefaults => ({
    family: 'qwen-image-21', label: 'Qwen Image 2.1', width: 1024, height: 1024, steps: 35, cfg: 5,
    textEncoder: 'qwen3vl_8b_int8_convrot.safetensors', textEncoders: [], usesNegativePrompt: true,
    referenceImages: 'optional', fastAvailable, fastSteps: 8,
  })

  // Bug: the page offers Fast when the Turbo LoRA is missing, or shows 35 steps while Fast is on.
  it('runs the fast steps at cfg 1 when fast is on and available', () => {
    assert.deepEqual(imageSampling(qwen21(true), true, 35, 5), { fast: true, steps: 8, cfg: 1 })
  })

  it('keeps the typed steps and cfg, and no fast, when the Turbo LoRA is missing', () => {
    assert.deepEqual(imageSampling(qwen21(false), true, 35, 5), { fast: false, steps: 35, cfg: 5 })
  })
})
