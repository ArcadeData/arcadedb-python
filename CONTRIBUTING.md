## How to contribute to ArcadeDB Python

This repository builds two Python packages that both import as `arcadedb`: `arcadedb` (the native build, the engine compiled by GraalVM into a shared library) and `arcadedb-jvm` (the JVM build, the Java engine in your process through JPype). The engine itself is upstream's, from [ArcadeData/arcadedb](https://github.com/ArcadeData/arcadedb), unmodified. See [Which package?](docs/modules/ROOT/pages/which-package.adoc) for the difference.

### Contribution License

ArcadeDB Python is licensed under the [Apache License 2.0](LICENSE). By submitting a contribution (pull request, patch, or any other form), you agree that your contribution is licensed under the same terms, as stated in Section 5 of the Apache License 2.0. You keep your copyright. By submitting a contribution, you represent that you have the right to license it under the Apache License 2.0, that is, the work is your own, or you have permission from the copyright holder.

#### **Did you find a bug?**

- **Do not open a GitHub issue if the bug is a security vulnerability.** Report it privately, as described in [SECURITY.md](SECURITY.md).

- **Ensure the bug was not already reported** by searching under [Issues](https://github.com/ArcadeData/arcadedb-python/issues).

- **Decide where it belongs.** A bug in the Python API, the packaging, or the build goes here. A problem that also shows in the Java API or in Studio is an engine bug: open it in [ArcadeData/arcadedb](https://github.com/ArcadeData/arcadedb/issues/new) with a Java or SQL reproduction.

- If you cannot find an open issue, [open a new one](https://github.com/ArcadeData/arcadedb-python/issues/new). Include a **title and clear description**, a **code sample** or a failing test, the package (`arcadedb` or `arcadedb-jvm`) and its version, the output of `python -c "import arcadedb; print(arcadedb.__backend__)"`, your Python version, and your platform.

#### **Did you write a patch that fixes a bug?**

- Open a new GitHub pull request with the patch. The description states the problem and the solution, and says `Closes #N` for the issue it fixes.

- Add a regression test: it fails on the old code and passes on the new.

#### **Do you intend to add a new feature or change an existing one?**

- Open an issue first that states the problem the change solves, and wait for feedback before you write much code.

- A change to engine behavior (SQL, openCypher, storage, the server) goes to [ArcadeData/arcadedb](https://github.com/ArcadeData/arcadedb). This repository wraps the engine for Python.

#### **Did you fix whitespace, format code, or make a purely cosmetic patch?**

Changes that are cosmetic in nature and do not add anything substantial to the stability, functionality, or testability will generally not be accepted.

#### **Are you adding a new dependency?**

Add a dependency (a Python extra, or anything bundled in a wheel) only when it is strictly necessary, and only when its license is compatible with Apache License 2.0: Apache 2.0, MIT, BSD, ISC, EPL, UPL, CC0. LGPL 2.1 or later, MPL-2.0, and CDDL are acceptable as unmodified libraries only. GPL (except GPL-2.0 with the Classpath Exception), AGPL, SSPL, BUSL, Elastic, and Commons Clause are not. Say in the pull request why the dependency is needed.

### Prepare your environment

You need [uv](https://docs.astral.sh/uv/), Git, and Python 3.11 to 3.15. This repository is a package definition, not a uv project (`pyproject.toml` sets `managed = false`), so there is no environment to sync. You build a wheel (or, for a change to Python files only, [borrow one](#change-python-code-without-building-a-wheel)), and `uv run --no-project --with <wheel>` makes a throwaway environment from it. Nothing is installed into your system Python.

```shell
git clone git@github.com:ArcadeData/arcadedb-python.git
cd arcadedb-python
```

### Change Python code without building a wheel

A change that touches only Python files (`src/arcadedb`, `tests`) needs no build. `scripts/dev_overlay.py` puts the Python sources of your checkout over a wheel that is already built, and runs a command against the result. The jars, the JRE, the native library and the generated files stay the wheel's. For the native wheel the script applies the rewrite of the wheel build (`nativize_sources` in `native/wheel/build_wheel.py`), so the Python text is what a built wheel would hold.

Take a wheel that CI built from `main`. You need the [GitHub CLI](https://cli.github.com/), signed in. The artifact of `arcadedb-jvm` is `wheel-<platform>` (`linux-amd64`, `linux-arm64`, `darwin-arm64`, `windows-amd64`; kept 7 days) from `test-jvm.yml`, and the artifact of `arcadedb` is `native-wheel-<platform>` (`linux-x86_64`, `linux-aarch64`, `macos-arm64`, `windows-x64`; kept 30 days) from `test-native.yml`.

```shell
gh run list -R ArcadeData/arcadedb-python --workflow test-jvm.yml --branch main --limit 5
gh run download <run id> -R ArcadeData/arcadedb-python --name wheel-linux-amd64 --dir .dev-overlay/wheels
W="$(ls .dev-overlay/wheels/arcadedb_jvm-*.whl | head -1)"
uv run --no-project --with "$W[test]" python scripts/dev_overlay.py -m pytest tests/test_core.py -v
```

The native wheel has no `test` extra, so name what the test file needs:

```shell
gh run list -R ArcadeData/arcadedb-python --workflow test-native.yml --branch main --limit 5
gh run download <run id> -R ArcadeData/arcadedb-python --name native-wheel-linux-x86_64 --dir .dev-overlay/wheels
W="$(ls .dev-overlay/wheels/arcadedb-*.whl | head -1)"
uv run --no-project --with "$W" --with pytest --with numpy python scripts/dev_overlay.py -m pytest tests/test_core.py -v
```

Everything after the script name runs as `python <arguments>` with the overlay first on `PYTHONPATH`, and the overlay is made again on every run, so your next edit is picked up. A released wheel works too (`--with "arcadedb-jvm[test]==<version>"`), as long as nothing the wheel is built from changed since the release; the script checks that and lists the files that changed.

When the shortcut is valid:

- Valid: a change to Python files only.
- Not valid: a change in `src/java` (the bridge jar), a change under `native/` (the C entry points, the native library, the wheel build), and a change that needs a newer engine than the wheel carries. Build the wheel for these.
- When the script prints a warning, the wheel is older than the files it is built from. The import or a test can then fail for a reason that is not in your change. Take a newer wheel.
- CI does not use the overlay. Every pull request still builds both wheels and runs the tests against them, so a green overlay run does not replace the checks.

### Build and test `arcadedb-jvm`

On Linux the build runs in Docker. On macOS and Windows it needs a JDK 25 or later. The jars come from the `arcadedata/arcadedb` Docker image.

```shell
./scripts/build.sh                                  # an arcadedb-jvm wheel for your platform in dist/
ARCADEDB_TAG=26.12.1-SNAPSHOT ./scripts/build.sh    # pin the arcadedata/arcadedb image (default: latest)
```

Tests run against the built wheel, not the source tree. Use `python -m pytest`, not the `pytest` entry point: with `--with`, the entry point does not see the packages of the environment.

```shell
W="$(ls dist/*.whl | head -1)"
uv run --no-project --with "$W[test]" python -m pytest                                    # all
uv run --no-project --with "$W[test]" python -m pytest tests/test_core.py -v              # one file
uv run --no-project --with "$W[test]" python -m pytest tests/test_core.py::TestX::test_y  # one test
```

If uv's cache still serves an older wheel of the same version after a rebuild, add `--reinstall-package arcadedb-jvm`. Changing Java code in `src/java` needs a rebuild. [CLAUDE.md](CLAUDE.md) has the rest of the build options.

### Build and test `arcadedb` (native)

The native image build takes about 5 to 30 minutes per platform and needs GraalVM Community Edition. Most changes to shared Python code are tested by CI, which builds the image and runs the tests against the installed wheel in `test-native.yml`. If you build it yourself, the steps are the ones in that workflow:

```shell
bash native/scripts/build-image.sh <outdir>
uv run --no-project --python 3.12 python native/wheel/build_wheel.py --lib-dir <outdir> --version <version> --engine <engine> --out <wheeldir>
```

`build-image.sh` takes GraalVM Community Edition 25.6.5.1 from `GRAALVM_HOME_P5`; set it to your install. `build_wheel.py` takes `--graalvm-home`.

`native/wheel/parity_wheel.py` runs the test suite against the installed wheel; its arguments are in the "Run the parity suite" step of `test-native.yml`. See [Continuous integration](docs/modules/ROOT/pages/development/ci.adoc) for when each workflow runs.

### Tests

- Every fix comes with a regression test. Write the test first and run every test the change could affect.
- No skips: CI fails on a skipped test that is not listed in `scripts/check_test_skips.py`. A test file that cannot run on a platform is a row, with its reason, in `WINDOWS_NOT_APPLICABLE` or `NATIVE_NOT_APPLICABLE` in `tests/conftest.py` (both feed `collect_ignore`), and a known engine bug uses a strict `xfail`.
- Never bind or address a hand-picked port in a test. Use `server.get_http_port()` or the `_free_ports()` pattern in `tests/test_server_wire_protocols.py`.
- Never assert on raw wall-clock time. A JVM pause makes it flaky.

### Pre-commit

This project uses [pre-commit](https://pre-commit.com/): ruff (lint, default rules E4/E7/E9/F at line length 88), black and isort (Python formatting), prettier (Java, XML, Markdown, JSON), shfmt and shellcheck (shell), hadolint (Dockerfile), pretty-format-yaml and the basic hygiene hooks (trailing whitespace, end-of-file, merge-conflict markers, large files, private keys), and actionlint (GitHub Actions). The settings live in `pyproject.toml` (`[tool.ruff]`), `.prettierrc.json` and `.shellcheckrc`.

Install the hooks once so they run on every commit:

```shell
uvx pre-commit install
```

Run them on the files you changed before you push, and again if something was reformatted:

```shell
uvx pre-commit run --files <changed files>
uvx pre-commit run --all-files
```

shellcheck and hadolint run as `docker_image` hooks (Docker pulls the images automatically, both locally and in CI). CI runs the same hooks on every pull request and push.

### Workflow

1. An [issue](https://github.com/ArcadeData/arcadedb-python/issues) states the problem.
2. Make a branch from `main`. Do not commit to `main`.
3. Open a pull request that says `Closes #N`. Fill in the pull request template (`.github/pull_request_template.md`): what changed, the issue, the timed result for a performance change, the docs you updated, and the checklist.
4. The checks must pass before a pull request is merged. A draft pull request skips the platform jobs; mark it ready for review to start them.

### What CI runs

CI has two tiers, so that a pull request does not wait for the macOS and Windows runners that the organisation shares with ArcadeData/arcadedb.

- **A pull request runs the fast tier**, which is meant to finish in about 10 minutes. The static checks (pre-commit, Bandit, the dependency audits) run as before. The builds and tests run on one platform and one Python, Linux x86-64 and Python 3.15: the `arcadedb-jvm` wheel with its tests in two shards and, when a native path changed, the native wheel with the parity suite in five shards. The native library is taken from a cache unless the pull request changes what it is built from. The examples and the other Python versions do not run. A pull request that changes only documentation runs no platform job.
- **`main` runs the full tier.** A push to `main` and the nightly run (03:00 to 04:00 UTC) test all four platforms (Linux x86-64, Linux arm64, macOS arm64 and Windows x86-64), more Python versions, and run the examples on each platform. A release tests every platform on every Python version.
- **To run the full tier on a pull request**, add the label `ci:full`, then push a commit or choose "Re-run all jobs" on its test workflows. The pull request then runs what a push to `main` runs. Use it for a change that can behave differently on another platform or Python: file paths, processes and signals, the wheel build, the native library, the examples, a workflow file. If you cannot add labels, ask for it in the pull request. Dependabot pull requests always run the full tier.

The wait of a pull request is the longer of the `arcadedb-jvm` tests and the native workflow. A pull request that changes the native library waits for its image build too. Time spent waiting for a shared runner comes on top.

A problem that only another platform, another Python or an example shows is found on `main` after the merge: the badges at the top of the README turn red, and the fix or the revert comes before the next release. A red full run on `main` or in the nightly runs also opens an issue, `Full CI is red on main: <workflow name>` (`report-red-main.yml`): one issue for each test workflow, a later red run adds a comment to it, a green run adds "Green again", and a person closes it. A known flaky failure goes under its own issue, such as #409 for the vector read-your-writes race, and the issue of the run is closed as a duplicate. [Continuous integration](docs/modules/ROOT/pages/development/ci.adoc) lists the legs of each event.

Windows is a lower priority than Linux and macOS. If a Windows job still fails after a rerun, fix it if that is cheap. Otherwise mark the test as expected to fail on Windows, link an issue, and release. Wrong results and data loss block a release on every platform.

A commit message starts with a short subject that says what changes and where, for example `Native find_nearest: send the query vector as one float32 array, not a Python list`. The body says why. Link the issue with `Closes #N` in the pull request.

### Performance changes

The [file import probe](https://github.com/ArcadeData/arcadedb-python/blob/main/scripts/file_import_probe.py) compares CSV and Parquet import methods on either wheel. Run it with `csv --check` or `parquet --check` to verify the data after reopening.

A change that claims a speed or memory difference comes with a timed A/B result: interleaved runs of the new build against `main`, a control run of `main` against itself to show the noise, and the median ratio with its interval. The page [Bulk loads and commit size](docs/modules/ROOT/pages/how-to/bulk-loads.adoc) states one such measurement, which compares one release with another.

The [native Arrow ingestion probe](https://github.com/ArcadeData/arcadedb-python/blob/main/scripts/native_arrow_ingest_probe.py) compares packed columns with the JSON fallback on identical data. Run it with `--check` to verify both paths after reopening the database without timing them.

### Documentation

The documentation lives in [`docs/`](docs/modules/ROOT/pages) as an Antora component (AsciiDoc) and covers only what is specific to the Python bindings. It is published at [docs.arcadedb.com/arcadedb-python](https://docs.arcadedb.com/arcadedb-python/) from `main`. A pull request that changes behavior updates the page that describes it, and `README.md` when it describes the same thing.

Link into the main ArcadeDB manual with `{arcadedb-docs-url}/<page>`, not with an `arcadedb::` xref. The `Docs` workflow builds the component as a site of its own and fails on any warning. To build it locally, run this from the repository root and open `docs/build/site/index.html`:

```shell
npx -p @antora/cli@3.2.1 -p @antora/site-generator@3.2.1 antora docs/antora-playbook.yml
```

The runnable scripts in [`examples/`](examples/README.md) are tested by CI too.

### Releases

Maintainers release both packages from a Git tag, one version a month after upstream releases the engine. The version rule and the steps are on the docs page [Release](docs/modules/ROOT/pages/development/release.adoc).

Thank you for contributing.
