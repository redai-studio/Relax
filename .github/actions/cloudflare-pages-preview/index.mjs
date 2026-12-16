import { readdirSync, statSync } from 'node:fs'
import { join } from 'node:path'

const marker = '<!-- cloudflare-pages-preview -->'

function matches(pr, run) {
  return (
    pr.state === 'open' &&
    pr.head.repo?.id === run.head_repository.id &&
    pr.head.ref === run.head_branch &&
    pr.head.sha === run.head_sha
  )
}

export async function prepare({ github, context, core }) {
  const run = context.payload.workflow_run
  if (!run.head_repository) return

  // GitHub often leaves workflow_run.pull_requests empty for forks.
  const owner = run.head_repository.full_name.split('/')[0]
  const { data } = await github.rest.pulls.list({
    ...context.repo,
    state: 'open',
    head: `${owner}:${run.head_branch}`,
  })
  const prs = data.filter((pr) => matches(pr, run))
  if (prs.length !== 1) return

  const site = join(process.env.RUNNER_TEMP, 'site')
  if (!statSync(join(site, 'index.html')).isFile()) throw new Error('Missing preview homepage')
  const reserved = ['functions', '_worker.js', '_headers', '_redirects', '_routes.json']
  for (const entry of readdirSync(site, { recursive: true, withFileTypes: true })) {
    if (entry.isSymbolicLink() || reserved.includes(entry.name.toLowerCase())) {
      throw new Error('Only static files can be published')
    }
  }
  core.setOutput('number', prs[0].number)
}

export async function comment({ github, context, number }) {
  const run = context.payload.workflow_run
  const target = { ...context.repo, issue_number: number }
  const comments = await github.paginate(github.rest.issues.listComments, target)
  const previous = comments.find(
    (c) => c.user.login === 'github-actions[bot]' && c.body?.startsWith(marker)
  )
  const { data: pr } = await github.rest.pulls.get({ ...context.repo, pull_number: number })
  if (!matches(pr, run)) return

  const { PAGES_PROJECT, PREVIEW_ALIAS, PREVIEW_URL } = process.env
  if (!PREVIEW_ALIAS || !PREVIEW_URL) throw new Error('Missing Pages preview URL')
  const alias = `https://${PREVIEW_ALIAS.replace(/^https:\/\//, '')}`
  const repo = `${context.serverUrl}/${context.repo.owner}/${context.repo.repo}`
  const logo =
    'https://user-images.githubusercontent.com/23264/106598434-9e719e00-654f-11eb-9e59-6167043cfa01.png'
  const body = `${marker}
## Deploying ${PAGES_PROJECT} with <img src="${logo}" width="16" alt=""> Cloudflare Pages

<table>
<tr><td><strong>Latest commit</strong></td><td><a href="${repo}/commit/${run.head_sha}"><code>${run.head_sha.slice(0, 7)}</code></a></td></tr>
<tr><td><strong>Status</strong></td><td>✅ Deploy successful!</td></tr>
<tr><td><strong>Preview URL</strong></td><td><a href="${PREVIEW_URL}">${PREVIEW_URL}</a></td></tr>
<tr><td><strong>Branch Preview URL</strong></td><td><a href="${alias}">${alias}</a></td></tr>
</table>

[View logs](${repo}/actions/runs/${context.runId}) · <sub>Public preview of unreviewed pull request content.</sub>`
  if (previous) {
    await github.rest.issues.updateComment({ ...context.repo, comment_id: previous.id, body })
  } else {
    await github.rest.issues.createComment({ ...target, body })
  }
}
