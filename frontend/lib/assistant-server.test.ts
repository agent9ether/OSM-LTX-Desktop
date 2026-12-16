import assert from 'node:assert/strict'
import { describe, it } from 'node:test'

import { assistantSelectionRequest, normalizeAssistantServerUrl } from './assistant-server.ts'

describe('assistant server selection request', () => {
  it('sends the server provider with the address completed to an OpenAI /v1 base', () => {
    // Bug: the form sends the wrong provider, or an address without /v1 the server cannot answer.
    assert.deepEqual(
      assistantSelectionRequest('server', undefined, { url: ' 127.0.0.1:1234/ ', model: ' org/qwen3 ', apiKey: '' }),
      { provider: 'server', local_model: null, server_url: 'http://127.0.0.1:1234/v1', server_model: 'org/qwen3', server_api_key: '' },
    )
    assert.equal(normalizeAssistantServerUrl('http://192.168.0.76:1234/api/v1'), 'http://192.168.0.76:1234/api/v1')
    // A saved key is kept when the field is left alone, and other providers carry no server fields.
    assert.equal('server_api_key' in assistantSelectionRequest('server', undefined, { url: 'h:1', model: 'm' }), false)
    assert.deepEqual(assistantSelectionRequest('local', 'qwen3.5:9b'), { provider: 'local', local_model: 'qwen3.5:9b' })
  })
})
