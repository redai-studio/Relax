# Relax Documentation

This directory contains the VitePress documentation site for Relax.

## Features

- 📚 Bilingual documentation (English & Chinese)
- 🎨 Beautiful VitePress theme with custom branding
- 🔍 Full-text search support
- 🖼️ **Image zoom functionality** - Click any image to view it in full size
- 📊 Mermaid diagram support
- 🌓 Dark mode support

## Development

```bash
# Install dependencies
npm install

# Start dev server
npm run docs:dev

# Build for production
npm run docs:build

# Preview production build
npm run docs:preview
```

## Structure

```
docs/
├── .vitepress/
│   ├── config.mts          # VitePress configuration
│   └── theme/              # Custom theme
├── public/                 # Static assets
├── en/                     # English documentation
│   ├── guide/              # English guides
│   │   ├── introduction.md
│   │   ├── installation.md
│   │   ├── quick-start.md
│   │   └── ...
│   ├── api/                # API documentation
│   ├── examples/           # Example documentation
│   └── index.md            # English homepage
├── zh/                     # Chinese documentation
│   ├── guide/              # Chinese guides
│   ├── api/                # API documentation
│   ├── examples/           # Example documentation
│   └── index.md            # Chinese homepage
├── draft/                  # Draft documentation
│   ├── design.md
│   ├── metrics_service_usage.md
│   └── ...
└── index.md                # Root homepage (defaults to Chinese)
```

## Adding New Pages

1. Create a new markdown file in the appropriate directory
2. Add the page to the sidebar in `.vitepress/config.mts`
3. Add translations if needed

## Image Zoom Feature

All images in the documentation support click-to-zoom functionality powered by `medium-zoom`.

**Usage:**

- Hover over any image to see the zoom cursor
- Click to enlarge the image
- Click again or press ESC to close

**Documentation:**

- [Quick Start Guide](QUICK_START_IMAGE_ZOOM.md)
- [Feature Details](IMAGE_ZOOM_FEATURE.md)
- [Implementation Summary](IMAGE_ZOOM_IMPLEMENTATION.md)
- [Testing Guide](TESTING_IMAGE_ZOOM.md)

## Deployment

The documentation can be deployed to:

- GitHub Pages
- Vercel
- Netlify
- Any static hosting service

See [VitePress deployment guide](https://vitepress.dev/guide/deploy) for details.

The site defaults to `/Relax/` for GitHub Pages and local development. Set `DOCS_BASE` to the [deployment path](https://vitepress.dev/reference/site-config#base) when hosting elsewhere. Use `/` for the domain root or a path such as `/docs/` for a subdirectory. Include the leading and trailing slashes. To preview a build locally, use the same value for `npm run docs:build` and `npm run docs:preview`.

### Cloudflare Pages production

Connect the repository to [Cloudflare Pages](https://developers.cloudflare.com/pages/configuration/git-integration/github-integration/) and choose `main` as the production branch. Build from the repository root and publish `docs/.vitepress/dist`. Set these production variables.

- `DOCS_BASE=/` serves the site at the root of each deployment URL.
- [`SKIP_DEPENDENCY_INSTALL=1`](https://developers.cloudflare.com/pages/configuration/build-image/#skip-dependency-install) skips the training dependencies in `requirements.txt`.

Use this build command to install only the documentation dependencies.

```sh
pip install fastapi pydantic && npm install && npm run docs:build
```

### Pull request previews

Every pull request, including drafts and forks, uses the same GitHub Actions build. When previews are enabled, look for the **Documentation preview** comment. It links to a [stable alias](https://developers.cloudflare.com/pages/configuration/preview-deployments/#preview-aliases) such as `pr-404.relaxrl.pages.dev` and a URL for the specific build. Anyone with the link can view the contributor's unreviewed site. A maintainer may need to approve a first-time contributor's workflow.

The PR build sets `DOCS_BASE=/` and keeps the static site for one day. The [publishing workflow](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#workflow_run) runs from the default branch. It checks the source repository, branch and commit, validates the archive, and [uploads the site to Pages](https://developers.cloudflare.com/pages/get-started/direct-upload/#wrangler-cli). Only the upload step receives Cloudflare credentials. Closing a PR stops further updates. Existing public deployments remain on Pages.

To enable previews after both workflows reach `main` in `redai-studio/Relax`:

1. Create the GitHub [environment](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) `docs-preview`. Restrict deployment branches to `main` and store `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN` as environment secrets. Limit the token to [Cloudflare Pages Edit](https://developers.cloudflare.com/pages/how-to/use-direct-upload-with-continuous-integration/) on the target account. This permission can cover other Pages projects in that account.
2. Set the repository Actions variable `CLOUDFLARE_PAGES_PROJECT` to the project name, e.g. `relaxrl`. Reserve `pr-<number>` for preview aliases. Keep production on `main`.
3. Verify a fork PR and a same-repository PR. In Cloudflare Pages, set [preview branch builds](https://developers.cloudflare.com/pages/configuration/branch-build-controls/) to **None** to avoid duplicate builds. Leave automatic production deployments enabled.

If a preview fails, follow the logs in the comment. Re-run the PR's **Deploy Docs to GitHub Pages** build for a fresh artifact, or push a new commit if the PR predates this workflow. Remove `CLOUDFLARE_PAGES_PROJECT` to stop preview publishing without changing production.
