# Releasing

1. Make sure `main` is green.
2. Tag the commit: `git tag v1.14.0 && git push origin v1.14.0`. Versions follow `v<major>.<minor>.<patch>`.
3. The `release` workflow builds the image, pushes it to GHCR, runs the database migrations and deploys the tag with Helm.
4. Watch the `production` environment in GitHub Actions until the deploy job is green.

Rolling back: tag the previous good commit with a new patch version and push the tag.
