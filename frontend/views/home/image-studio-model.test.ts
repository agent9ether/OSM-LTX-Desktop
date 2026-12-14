import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { batchSeeds, snapSide } from './image-studio-model.ts'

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
