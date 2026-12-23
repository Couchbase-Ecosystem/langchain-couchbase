# AGENTS.md

Instructions for automated agents (and humans) maintaining `langchain-couchbase`.
CONTRIBUTING.md has the full contributor guide; this file covers the rules and
gotchas for dependency, CI, release, and integration-validation work.

## Toolchain

- Package manager is **uv** with a committed `uv.lock`; the build backend is
  `hatchling`. Do not switch to Poetry, pip-tools, or another tool.
- The uv version is pinned in one place: `[tool.uv] required-version` in
  `pyproject.toml`. `astral-sh/setup-uv` reads it in CI, and a local uv outside
  the range fails loudly. Raise it deliberately, in its own change.
- `.python-version` (3.11, the floor) is what a plain local `uv sync` uses. CI
  picks each job's Python through `setup-uv`'s `python-version` input.
- Dev tooling lives in PEP 735 `[dependency-groups]` (`test`, `lint`, `typing`,
  `codespell`, `docs`), never in published extras. A plain `uv sync` installs
  `test`, `lint` and `typing` (`[tool.uv] default-groups`); CI jobs pass
  `--no-default-groups --group ...` explicitly.
- CI runs with `UV_LOCKED=1` (a stale `uv.lock` fails the job) and
  `UV_NO_SYNC=1` (so `uv run` in the Makefile doesn't re-sync).
- Supported Python: `>=3.11,<4.0`. CI runs lint/unit/compile jobs on 3.11, 3.12, 3.13, 3.14, and 3.15.

## Dependency policy

- The `couchbase` Python SDK range (`>=4.4.0,<5.0.0`) is **intentionally broad**
  so users can stay on any currently supported 4.x SDK. Do not narrow it during
  routine dependency updates. Change it only with an explicit compatibility
  rationale and integration-test evidence at the new lower bound.
  The one exception is per Python version: on newer Pythons the floor is the
  first SDK with wheels for them (4.6.0 on 3.14, 4.7.0 on 3.15+); older SDKs
  only build from source there, which made the minimum-version job compile
  the SDK. When a new Python version is added, check which SDK first ships
  wheels for it (look at the release's files on PyPI, including abi3 wheels).
- Ranges are explicit PEP 440 (`>=X,<next major`); there is no caret syntax.
- Routine refresh: `uv lock --upgrade` (stays inside the declared ranges), then
  `uv tree --outdated --depth 1 --all-groups` to find range-blocked bumps.
  Bump dev/test tooling ranges only when lint and tests stay green.
- CI also runs the unit tests with every direct dependency at the **lowest**
  version its range allows (`uv pip compile --resolution lowest-direct`, in
  `_test.yml` and the release workflow), so lower bounds are actually tested.
- `langchain-core` / `langchain-classic` minimums are user-facing; raise them
  only when the code needs a newer API.

## Validation

```bash
uv sync                   # test + lint + typing groups
make lint                 # ruff check + ruff format --diff + mypy (package and tests)
make test                 # unit tests, network disabled
uv run pytest -m compile tests/integration_tests   # import/compile check
make integration_tests    # needs a live Couchbase target, see below
```

The unit suite is small; the integration suite (44 tests) is the real
regression gate for dependency changes, so run it whenever dependencies change.

### Integration tests against a local Couchbase

1. Start Couchbase Server **8.0+** (Query vector indexes need 8.0) with the Data,
   Query, Index, and Search services. To keep Server 7.6 coverage, also run the
   Search vector store, cache, and chat-history tests against 7.6.x;
   `test_query_vector_store.py` needs 8.0.
2. Create bucket `langchain`, scope `langchain`, and collections `vector_docs`,
   `cache_docs`, `semantic_cache_docs`, `chat_messages`.
3. Create the two Search indexes from `tests/fixtures/*.json`: replace the
   `<<BUCKET_NAME>>`/`<<SCOPE_NAME>>`/`<<COLLECTION_NAME>>`/`<<INDEX_NAME>>`
   placeholders, drop `uuid`/`sourceUUID`, and `PUT` them to
   `/api/bucket/langchain/scope/langchain/index/<name>` on port 8094.
   Use `langchain_vector_index` (on `vector_docs`) and `langchain_cache_index`
   (on `semantic_cache_docs`).
4. Export the `COUCHBASE_*` variables listed in CONTRIBUTING.md and run
   `make integration_tests`.

If host port 11210 is taken, run Couchbase without published ports and run the
tests in a container that shares its network
(`docker run --network container:<couchbase-container> ...`) so
`couchbase://localhost` works.

The tests use fixed `sleep`s for index consistency, so on a cold cluster the
first run can flake (seen on `test_memory_with_message_store`). Re-run before
treating a single failure as a regression.

## CI

- `CI` (`check_diffs.yml`): lint, unit tests, and integration-test compile on
  every PR and push to `main`.
- `Integration tests` (`_integration_test.yml`): runs on PRs and nightly against
  the team's Capella cluster, using repository variables and the
  `COUCHBASE_PASSWORD` secret. On PRs it runs every supported Python version
  **one at a time** (`max-parallel: 1`); the nightly runs only 3.11, matching
  the release workflow. It holds the `integration-tests-capella`
  concurrency group, because the tests wipe shared collections and reuse fixed
  index names and document keys. Do not parallelize it without first giving each
  job its own collections and indexes. A manual dispatch can target a single
  version. The release workflow's pre-release integration tests use the same
  cluster but not the group, so don't dispatch a release while an integration
  run is in progress. GitHub disables the nightly schedule after 60 days
  without commits; re-enable it in the Actions tab when that happens.
  The sparse and hybrid tests (`test_query_vector_store_sparse.py`) and the
  Search rank fusion tests (`test_search_vector_store_rank_fusion.py`) need
  Server 8.5 and skip on older clusters. The team's Capella cluster is not on
  8.5 yet, so they always skip in CI until it is upgraded: run them against a
  local 8.5 build when changing sparse, hybrid or rank fusion code.
- `Build and Deploy Sphinx Docs`: builds on PRs, and deploys to GitHub Pages on
  push to `main`.

## Releases

Releases are **manual workflow dispatches**: `release` (`_release.yml`) is run
from `main` by a maintainer. It builds the package (`uv build`), publishes to
TestPyPI, runs pre-release checks (including integration tests), publishes to
PyPI through trusted publishing (`pypa/gh-action-pypi-publish`), then creates
the `langchain-couchbase==<version>` tag and GitHub release. The version comes
from `pyproject.toml` (`uv version --bump patch|minor|major`).

Release candidates go through the same workflow: set e.g. `1.3.0rc1` with
`uv version --bump minor --bump rc` (later `--bump rc` again for `rc2`, then
`--bump stable` for `1.3.0`). Alpha, beta, rc and dev versions are published to
PyPI as pre-releases (pip installs them only with `--pre` or an exact pin) and
marked as pre-releases on GitHub. An rc's release notes cover changes since the
most recent tag; the final release's notes cover changes since the last stable
release.

To try the build and TestPyPI upload without releasing, dispatch `test-release`
(`_test_release.yml`) from any branch. It uploads the version in
`pyproject.toml`, or the optional `version` input if given (set for the build
only; nothing is committed), then checks that TestPyPI serves exactly the
built files. TestPyPI never accepts a version twice, so a version already
there fails the upload: bump `pyproject.toml` or pass a new version (e.g.
`1.2.1.dev1`). It needs `_test_release.yml`
registered as a trusted publisher on the TestPyPI project, alongside
`_release.yml`. PR CI already builds the package and import-checks the wheel
on every PR (`build` job in `check_diffs.yml`), without publishing.

Agents must **not** dispatch the release or test-release workflows, create tags or GitHub
releases, publish to PyPI, or deploy docs without explicit maintainer approval.
Merging to `main` publishes nothing except the docs site.
