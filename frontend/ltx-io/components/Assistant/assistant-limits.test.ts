import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { limitRows, limitsRequest, type AssistantLimits } from './assistant-limits.ts'

const values = { reply_tokens: 8192, history_kb: 128, model_requests: 16, tool_calls: 24, jobs: 12 }

function limits(overrides: Partial<typeof values>): AssistantLimits {
  return {
    provider: 'server', server_context_tokens: 144384, auto_compact: false,
    defaults: values, effective: { ...values, ...overrides },
    overrides: { reply_tokens: null, history_kb: null, model_requests: null, tool_calls: null, jobs: null, ...overrides },
  }
}

describe('limitRows', () => {
  // Bug: the panel shows the defaults instead of what is in effect, or does not mark what was changed.
  it('shows the value in effect and marks changed ones', () => {
    const rows = limitRows(limits({ jobs: 20 }))
    const jobs = rows.find((row) => row.key === 'jobs')!
    assert.equal(jobs.value, 20)
    assert.equal(jobs.changed, true)
    assert.equal(rows.find((row) => row.key === 'reply_tokens')!.changed, false)
  })

  it('shows every limit, including auto history from the server', () => {
    const rows = limitRows(limits({}))
    assert.deepEqual(rows.map((row) => row.key), ['reply_tokens', 'history_kb', 'model_requests', 'tool_calls', 'jobs'])
    assert.equal(rows.find((row) => row.key === 'history_kb')!.value, 128)
  })
})

describe('limitsRequest', () => {
  // Bug (9): the steering switch shows on, but Save never sends it, so messages still wait for the videos.
  it('sends the steering and auto-compact switches with the typed limits', () => {
    assert.deepEqual(limitsRequest({ jobs: '20' }, { autoCompact: false, steer: true }), { auto_compact: false, steer: true, jobs: 20 })
    assert.equal(limitsRequest({}, { autoCompact: true, steer: false }).steer, false)
  })
})
