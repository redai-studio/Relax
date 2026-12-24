const pools = {
  H20: ['self-hosted', 'linux', 'x64', 'h20', 'gpu'],
  '910C': ['self-hosted', 'linux', 'arm64', '910c', 'npu'],
}
const workflows = ['.github/workflows/unittest.yml', '.github/workflows/integration-test.yml']

async function activeJobs(github, repo) {
  const { listWorkflowRunsForRepo, listJobsForWorkflowRun } = github.rest.actions
  const runs = new Set()
  // A run can change status between pages, and a running matrix can still have queued jobs.
  for (const status of ['queued', 'in_progress']) {
    const results = await github.paginate(listWorkflowRunsForRepo, {
      ...repo,
      status,
      per_page: 100,
    })
    for (const run of results) {
      if (workflows.includes(run.path)) runs.add(run.id)
    }
  }

  const jobs = []
  for (const run_id of runs) {
    const matrix = await github.paginate(listJobsForWorkflowRun, {
      ...repo,
      run_id,
      filter: 'latest',
      per_page: 100,
    })
    for (const job of matrix) {
      if (job.status === 'queued' || job.status === 'in_progress') {
        jobs.push({ ...job, labels: job.labels.map((label) => label.toLowerCase()) })
      }
    }
  }
  return jobs
}

function demand(jobs) {
  const queued = jobs.filter((job) => job.status === 'queued').length
  return `${queued} queued, ${jobs.length - queued} running`
}

function plan(runners, jobs) {
  const internal = jobs.filter((job) => !job.labels.includes('external'))
  const external = jobs.filter((job) => job.labels.includes('external'))
  // Keep capacity for running internal jobs even when their queue has just drained.
  const target = Math.max(1, Math.min(external.length, runners.length - internal.length))
  const serving = new Set(external.map((job) => job.runner_id))
  // Keep external jobs on shared slots and lend idle runners before busy internal ones.
  const priority = (runner) => (serving.has(runner.id) ? 0 : runner.busy ? 2 : 1)
  runners.sort(
    (a, b) => priority(a) - priority(b) || Number(b.shared) - Number(a.shared) || a.id - b.id
  )
  const add = runners.slice(0, target).filter((runner) => !runner.shared)
  const remove = runners.slice(target).filter((runner) => runner.shared)
  return { internal, external, target, add, remove }
}

export async function scaleRunners({ github, context, core, dryRun = true }) {
  if (dryRun) core.info('Dry run. No runner labels will be changed.')
  const repo = context.repo
  const jobs = await activeJobs(github, repo)
  const inventory = await github.paginate('GET /repos/{owner}/{repo}/actions/runners', {
    ...repo,
    per_page: 100,
  })
  const online = inventory
    .filter((runner) => runner.status === 'online')
    .map((runner) => {
      const labels = runner.labels.map((label) => label.name.toLowerCase())
      return { ...runner, labels, shared: labels.includes('external') }
    })

  for (const [name, labels] of Object.entries(pools)) {
    const matches = (item) => labels.every((label) => item.labels.includes(label))
    const runners = online.filter(matches)
    if (!runners.length) {
      core.warning(`No online ${name} runners`)
      continue
    }
    const { internal, external, target, add, remove } = plan(runners, jobs.filter(matches))
    const shared = runners.filter((runner) => runner.shared).length
    core.info(
      `${name} (${runners.length} online) internal ${demand(internal)}, external ${demand(external)}, shared ${shared} -> ${target}`
    )

    // Add first so a failed request cannot remove the last shared runner.
    for (const runner of add) {
      core.info(`Add external to ${runner.name}`)
      if (!dryRun) {
        await github.request('POST /repos/{owner}/{repo}/actions/runners/{runner_id}/labels', {
          ...repo,
          runner_id: runner.id,
          labels: ['external'],
        })
      }
    }
    for (const runner of remove) {
      core.info(`Remove external from ${runner.name}`)
      if (!dryRun) {
        await github.request(
          'DELETE /repos/{owner}/{repo}/actions/runners/{runner_id}/labels/{name}',
          {
            ...repo,
            runner_id: runner.id,
            name: 'external',
          }
        )
      }
    }
  }
}
