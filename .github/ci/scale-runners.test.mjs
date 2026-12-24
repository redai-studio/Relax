import assert from 'node:assert/strict'
import test from 'node:test'

import { scaleRunners } from './scale-runners.mjs'

const h20 = ['self-hosted', 'linux', 'x64', 'h20', 'gpu']
const npu = ['self-hosted', 'linux', 'arm64', '910c', 'npu']

function runner(id, labels, shared) {
  return {
    id,
    name: `R${id}`,
    status: 'online',
    labels: (shared ? [...labels, 'external'] : labels).map((name) => ({ name })),
  }
}

async function labelChanges(runners, jobs) {
  const changes = { add: [], remove: [] }
  const actions = { listWorkflowRunsForRepo: 'runs', listJobsForWorkflowRun: 'jobs' }
  const inventory = '/repos/{owner}/{repo}/actions/runners'
  const github = {
    rest: { actions },
    async paginate(route, { status }) {
      if (route === 'runs') {
        return status === 'in_progress' ? [{ id: 1, path: '.github/workflows/unittest.yml' }] : []
      }
      if (route === 'jobs') return jobs
      assert.equal(route, `GET ${inventory}`)
      return runners
    },
    async request(route, params) {
      if (route === `POST ${inventory}/{runner_id}/labels`) {
        assert.deepEqual(params.labels, ['external'])
        changes.add.push(params.runner_id)
      } else {
        assert.equal(route, `DELETE ${inventory}/{runner_id}/labels/{name}`)
        assert.equal(params.name, 'external')
        changes.remove.push(params.runner_id)
      }
    },
  }
  const core = { info() {}, warning() {} }
  await scaleRunners({ github, context: { repo: {} }, core, dryRun: false })
  return changes
}

test('keeps nine of twelve H20 runners shared after external work drains', async () => {
  const runners = Array.from({ length: 12 }, (_, i) => runner(12 - i, h20, true))
  const jobs = Array.from({ length: 3 }, () => ({ status: 'in_progress', labels: h20 }))

  assert.deepEqual(await labelChanges(runners, jobs), { add: [], remove: [10, 11, 12] })
})

test('shares all twelve H20 runners even with only three external jobs', async () => {
  const runners = Array.from({ length: 12 }, (_, i) => runner(i + 1, h20, i === 0))
  const labels = [...h20, 'external']
  const jobs = ['in_progress', 'queued', 'queued'].map((status) => ({ status, labels }))

  assert.deepEqual(await labelChanges(runners, jobs), {
    add: [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    remove: [],
  })
})

test('counts internal jobs per pool and keeps the first runner shared even when busy', async () => {
  const runners = [
    { ...runner(1, h20, true), busy: true },
    runner(2, h20, true),
    runner(3, h20, true),
    ...[4, 5, 6, 7].map((id) => runner(id, npu, id === 4)),
  ]
  const jobs = [
    { status: 'in_progress', labels: h20 },
    { status: 'queued', labels: h20 },
    { status: 'queued', labels: h20 },
    { status: 'queued', labels: [...h20, 'external'] },
    { status: 'in_progress', labels: npu },
    { status: 'queued', labels: npu },
  ]

  assert.deepEqual(await labelChanges(runners, jobs), { add: [5], remove: [2, 3] })
})
