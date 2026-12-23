const external = 'External Contributor'

function parseRoster(roster) {
  let config
  try {
    config = JSON.parse(roster)
  } catch {
    throw new Error('CI_CONTRIBUTORS must be a JSON object.')
  }
  const { members, partners, agents } = config
  const isList = (value) =>
    Array.isArray(value) && value.every((login) => typeof login === 'string')
  if (
    !isList(members) ||
    !isList(agents) ||
    !partners ||
    typeof partners !== 'object' ||
    Array.isArray(partners) ||
    !Object.values(partners).every(isList)
  ) {
    throw new Error(
      'Expected a members array, a partners object of login arrays and an agents array.'
    )
  }
  return config
}

function classify({ members, partners, agents }, author) {
  const matches = (logins) => logins.some((login) => login.toLowerCase() === author.toLowerCase())
  if (matches(members) || matches(agents)) return null
  for (const [partner, logins] of Object.entries(partners)) {
    if (matches(logins)) return partner
  }
  return external
}

function poolContext(pr) {
  return `CI runner pool / PR #${pr.number}`
}

export async function classifyPullRequest({ github, context, roster }) {
  const pr = context.payload.pull_request
  const config = roster ? parseRoster(roster) : null
  const label = config ? classify(config, pr.user.login) : null

  // Publish only the routing decision. PR code never needs the roster or a write token.
  await github.rest.repos.createCommitStatus({
    ...context.repo,
    sha: pr.head.sha,
    context: poolContext(pr),
    state: 'success',
    description: label === external ? 'external' : 'all',
  })

  if (!config) return
  const managed = new Set([external, ...Object.keys(config.partners)])
  const issue = { ...context.repo, issue_number: pr.number }
  const current = await github.paginate(github.rest.issues.listLabelsOnIssue, issue)
  if (label && !current.some((item) => item.name === label)) {
    const labels = await github.paginate(github.rest.issues.listLabelsForRepo, {
      ...context.repo,
      per_page: 100,
    })
    if (!labels.some((item) => item.name === label)) {
      try {
        await github.rest.issues.createLabel({ ...context.repo, name: label })
      } catch (error) {
        // Two PRs can introduce the same label concurrently.
        if (!error.response?.data?.errors?.some((item) => item.code === 'already_exists'))
          throw error
      }
    }
    await github.rest.issues.addLabels({ ...issue, labels: [label] })
  }
  for (const { name } of current) {
    if (managed.has(name) && name !== label)
      await github.rest.issues.removeLabel({ ...issue, name })
  }
}

export async function useAllRunners({ github, context, core }) {
  // Decide once per test workflow, before any jobs queue. Beijing time is UTC+8.
  const hour = (new Date().getUTCHours() + 8) % 24
  if (hour >= 23 || hour < 8) return true

  const pr = context.payload.pull_request
  // pull_request and pull_request_target start independently. A missing decision
  // must not give an external PR access to the full pool.
  for (let attempt = 0; attempt < 12; attempt++) {
    if (attempt) await new Promise((resolve) => setTimeout(resolve, 5000))
    const { data } = await github.rest.repos.listCommitStatusesForRef({
      ...context.repo,
      ref: pr.head.sha,
      per_page: 100,
    })
    const status = data.find(
      (item) => item.context === poolContext(pr) && item.creator?.login === 'github-actions[bot]'
    )
    if (status) return status.state === 'success' && status.description === 'all'
  }
  core.warning('No runner pool decision for this PR head. Using external runners.')
  return false
}
