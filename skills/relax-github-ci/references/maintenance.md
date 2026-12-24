# CI maintenance

## Implementation and configuration

| Location / setting | Responsibility |
| --- | --- |
| `.github/ci/config.json` | Workflow and job mappings for rerun and cancel commands |
| `.github/actions/ci-commands/` | Comment commands using workflow `GITHUB_TOKEN` |
| `.github/workflows/pr-welcome.yml` | Resolve PRs, publish runner pool decisions and label new PRs |
| `.github/workflows/select-runners.yml` | Choose the runner pool for unit and integration tests |
| `.github/workflows/scale-runners.yml` | Adjust the `external` labels on repository runners every 20 minutes |
| `.github/ci/scale-runners.mjs` | Measure demand and plan label changes separately for H20 and 910C |
| `.github/actions/pr-welcome/` | Welcome publisher, live merge requirements and bilingual Markdown template |
| `.github/workflows/review-signal.yml` | Unprivileged review event relay; consumers subscribe to `Review Signal` via `workflow_run` |
| Secret `WELCOME_BOT_TOKEN` | Credential belonging to the welcome bot, with permission to write PR comments and read team membership (`read:org`, or organization Members read for a fine-grained token) |
| Variable `WELCOME_BOT_LOGIN` | Required welcome account login; must match the token owner |

Verify workflow filenames and job names when changing targets. Only welcome publishing needs the bot secret; the action verifies its account before posting.

Comment commands and welcome publishing load trusted default-branch code. Configure Nyanpasu's `/review` wake word separately. For a native GitHub stack, `pull_request.branches` matches the stack base; manually chaining PR base branches has different trigger semantics.

The welcome comment refreshes on PR changes, review signal runs and configured CI workflow runs. Add new CI workflow names to `pr-welcome.yml` when extending CI. Fork runs with empty PR associations are resolved using both head repository and branch; publishing is serialized per PR. The relay does not execute PR code or pass credentials to consumers.

Merge status reads active rulesets, classic branch protection, current reviews and required checks. The requirement table covers approval count, required Team approvals and aggregate CI status. Team candidates exclude the PR author; approvals only count when GitHub reports repository push access. The approval-count row puts the minimum count and write-access requirement in the status column, alongside approvals and requests for changes. Conditional team file patterns remain marked for GitHub to decide. Bypass eligibility is not inferred from a bot's limited view.

CI uses GraphQL status-check contexts and GitHub's `isRequired(pullRequestNumber)` flag, preferring the test merge commit when a required context is present there. Missing required contexts remain pending. API errors fail the refresh instead of being converted into unknown rows; an absent classic branch-protection rule and inaccessible Team membership are handled explicitly.

The comment shows the contribution guide first, CI commands second and merge requirements last. The greeting mentions the PR author; reviewer usernames in merge requirements are inline code without mentions. CI is summarized without listing individual checks. The merge block contains GitHub's overall state and the requirement table without footer links. Other rules, including latest-push approval, are represented only by the overall state; no push-history, commit-comparison or review-thread queries are made. Fetching all active rules does not provide a complete GitHub merge-eligibility verdict: the status renderer interprets the three supported categories, while GitHub decides the final status and bypass eligibility.

## Contributor labels and shared runners

1. In **Settings → Environments**, create `scale-runners`. Under **Deployment branches and tags**, choose **Selected branches and tags** and add only the exact branch `main`. Leave tags disallowed. Save this restriction before adding any secrets.
2. Add `CI_RUNNER_TOKEN` only to **Environment secrets** for `scale-runners`. Use a fine-grained token limited to this repository with **Actions: read** and **Administration: write**. Remove any repository or organization secret exposing the same token to other workflows. The workflow's branch check alone cannot protect a repository secret.
3. Set the repository Actions variable `CI_CONTRIBUTORS` to JSON such as `{"members":["alice"],"partners":{"Ascend":["bob"],"AMD":[]},"agents":["example-bot"]}`. Login matching ignores case. Members and agents receive no contributor label. Use plain names as keys in `partners`. The welcome workflow adds the prefix automatically, producing labels such as `partner: Ascend` and `partner: AMD`. All three groups can use every compatible runner. Other PR authors receive `External Contributor`. An unset variable leaves routing disabled. Only include public GitHub logins and partner names, as the variable can appear in workflow logs.

**Welcome Contributors** reads the variable from trusted default-branch code on `pull_request_target`. Its `resolve` job uses `GITHUB_TOKEN` to publish the author's runner pool as a commit status for the PR number and head SHA on `opened`, `reopened` and `synchronize`. Only `opened` adds a contributor label. Rerunning that event can restore a missing label. Review and CI completion events only refresh the welcome comment.

After changing the roster, rerun **Welcome Contributors** for the current head's opening, reopening or push event before rerunning the whole test workflow. Update any existing PR labels manually.

Each unit or integration test workflow selects its runner pool once in **Select runners**. External PRs and PRs with a missing decision require `external` at all hours. Members, partners, agents, pushes and manual dispatches can use every compatible runner. Jobs that are already queued keep their requested labels and can run as soon as a matching runner becomes available.

## Scaling external runners

**Scale external runners** is scheduled on the default branch every 20 minutes at :03, :23 and :43. It calculates `max(1, online runners - queued internal jobs - running internal jobs)` separately for H20 and 910C, skipping pools with no online runners. Counts come from the latest unit and integration test attempts, including CPU jobs on H20. External job counts are logged for visibility only. With 12 online H20 runners and three internal jobs, nine runners stay shared even when the external queue is empty.

The workflow sorts online runners in each pool by name in numeric order and shares the first N, regardless of whether they are busy. With all H20 runners online, three shared slots use M01 R01–R03. A seventh slot uses M02 R01. This keeps labels stable as jobs start and finish. An internal job can occupy a shared runner while an unshared runner sits idle. Accelerator locks can also limit concurrency on the same host.

An external burst can fill every shared runner before the next check. New internal jobs can use any compatible runner but may have to wait for a job to finish. The workflow adds labels before removing them. Label changes affect future assignments and never interrupt running jobs. GitHub can [delay or drop scheduled runs](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule), so the wait can exceed 20 minutes.

Run **Scale external runners** manually on the default branch with `dry-run` enabled to inspect the counts and planned changes. Disable `dry-run` to apply immediately. Verify the labels under **Settings → Actions → Runners**. A label write failure stops changes to that pool for the current run. The workflow finishes the other pool and reports all failed pools. The next run reads the current labels and retries outstanding changes.

## Validation

Use Node.js 24 for ESM checks, run `node --test .github/ci/scale-runners.test.mjs` for runner scaling and run `pre-commit run --all-files`. Validate changed workflows and render the welcome template after editing it. The oxfmt hook uses `ShigureLab/oxfmt-pre-commit-mirror`; its version and file scope are configured in `.pre-commit-config.yaml`.

After deploying to the default branch, verify welcome publishing, command permissions, rerun/cancel, contributor labels and runner selection on a disposable draft PR. Local checks do not establish live token permissions or GPU/NPU execution.
