# CI maintenance

## Implementation and configuration

| Location / setting | Responsibility |
| --- | --- |
| `.github/ci/config.json` | Workflow and job mappings for rerun and cancel commands |
| `.github/actions/ci-commands/` | Comment commands using workflow `GITHUB_TOKEN` |
| `.github/workflows/pr-welcome.yml` | Resolve PRs, publish runner pool decisions and label new PRs |
| `.github/workflows/select-runners.yml` | Choose the runner pool for unit and integration tests |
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

1. In repository **Settings → Actions → Runners**, add the permanent `external` label to the six runners on H20 M01 and to 910C R01–R02. Verify that both hardware pools have online runners with this label after replacing or re-registering runners. The workflows need no runner administration credentials.
2. Set the repository Actions variable `CI_CONTRIBUTORS` to JSON such as `{"members":["alice"],"partners":{"Ascend":["bob"],"AMD":[]},"agents":["example-bot"]}`. Login matching ignores case. Members and agents receive no contributor label. Use plain names as keys in `partners`. The welcome workflow adds the prefix automatically, producing labels such as `partner: Ascend` and `partner: AMD`. All three groups can use every compatible runner. Other PR authors receive `External Contributor`. An unset variable leaves routing disabled. Only include public GitHub logins and partner names, as the variable can appear in workflow logs.

**Welcome Contributors** reads the variable from trusted default-branch code on `pull_request_target`. Its `resolve` job uses `GITHUB_TOKEN` to publish the author's runner pool as a commit status for the PR number and head SHA on `opened`, `reopened` and `synchronize`. It adds a contributor label only on the first run of `opened`. Later events and reruns leave labels untouched. Review and CI completion events only refresh the welcome comment.

After changing the roster, rerun **Welcome Contributors** for the current head's opening, reopening or push event before rerunning the whole test workflow. Update any existing PR labels manually.

Each unit or integration test workflow selects its runner pool once in **Select runners** using Beijing time (UTC+8). From 08:00 until 23:00, the selector waits up to about a minute for the status. External PRs and PRs with a missing decision require the additional `external` runner label. From 23:00 until 08:00, the selector skips the status lookup and opens all compatible runners to every PR. Pushes and manual dispatches always use all compatible runners.

Queued jobs keep their original runner requirements across both time boundaries. A full workflow rerun reevaluates the time. Rerunning a single job can reuse the previous runner selection. Runner labels control scheduling only. The 910C runners share a device pool.

## Validation

Use Node.js 24 for ESM checks and run `pre-commit run --all-files`. Validate changed workflows and render the welcome template after editing it. The oxfmt hook uses `ShigureLab/oxfmt-pre-commit-mirror`; its version and file scope are configured in `.pre-commit-config.yaml`.

After deploying to the default branch, verify welcome publishing, command permissions, rerun/cancel, contributor labels and runner selection on a disposable draft PR. Local checks do not establish live token permissions or GPU/NPU execution.
