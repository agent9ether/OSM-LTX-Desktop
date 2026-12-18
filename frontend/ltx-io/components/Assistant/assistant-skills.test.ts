import assert from 'node:assert/strict'
import { describe, it } from 'node:test'
import { emptySkillForm, skillForm, skillRequest, type AssistantSkill } from './assistant-skills.ts'

const tied: AssistantSkill = {
  id: 'salt-looks', name: 'Salt looks', description: 'House style.', body: 'Teal grade.',
  enabled: true, project: 'project-a', builtin: false, error: '',
}

describe('skillRequest', () => {
  // 15
  it('saves the open project for "This project only" and no project for "All projects"', () => {
    // Bug: a project skill is saved for every project, or an "all projects" skill keeps a stale project.
    const form = { ...emptySkillForm(), name: ' Noir ', description: ' Hard light. ', body: 'Steps' }
    assert.equal(skillRequest({ ...form, scope: 'project' }, 'project-b').project, 'project-b')
    assert.equal(skillRequest({ ...form, scope: 'all' }, 'project-b', 'project-a').project, '')
    assert.deepEqual(skillRequest(form, null), { name: 'Noir', description: 'Hard light.', body: 'Steps', enabled: true, project: '' })
  })

  // 16
  it('keeps the project of a project skill edited with no project open', () => {
    // Bug: editing a project-only skill from the home screen turns it into an every-project skill.
    const form = skillForm(tied)
    assert.equal(form.scope, 'project')
    assert.equal(skillRequest(form, null, tied.project).project, 'project-a')
  })
})
