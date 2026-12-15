import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { ggufChooseEndpoint } from './gguf-models.ts'

describe('ggufChooseEndpoint', () => {
  it('sends a text encoder choice to the text encoder route, not the transformer one', () => {
    // Bug: Use on an encoder row changes the transformer setting, or nothing.
    assert.equal(ggufChooseEndpoint('text_encoder'), 'useGgufTextEncoder')
    assert.equal(ggufChooseEndpoint('transformer'), 'useGgufTransformer')
  })
})
