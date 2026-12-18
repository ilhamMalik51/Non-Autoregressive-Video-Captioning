## Project Domain

PyTorch implementation of *Non-Autoregressive Coarse-to-Fine Video Captioning*
(AAAI 2021). Entry points are `train.py`, `translate.py`, `prepare_corpora.py`
and `dataloader.py`/`opts.py` for data and CLI config. `coco-caption/` is
vendored evaluation code (COCO metrics) and is not ours to edit.

## Project Setup and Management

- Target Python 3.12: don't use syntax newer than 3.12.
- Dependency management: `uv` and `pyproject.toml`. Never use `pip`
  or a `requirements.txt` file. Note: `pyproject.toml` and `uv.lock` do
  not exist yet — create `pyproject.toml` (via `uv init`/`uv add`) the
  first time a dependency or dev tool is needed; until then, run the
  existing scripts with the system Python.
- Add a dependency with `uv add <package>`. Never use `uv pip`
  for dependencies.
- Adding tooling (ruff, pytest, etc.) is always allowed; ask before
  adding any runtime dependency to the model code.
- Branch from `master` (the default branch here, not `main`) as
  `feature/<name>` and use Conventional Commits.
- Stage changes for review. Don't commit to `master` or push without
  being asked.

## Coding Conventions

- Type-hint public functions and methods, including their return types.
- Use `pathlib` for path management. Don't use `os.path`.
- Prefer f-strings over `str.format()` or `%` formatting.
- Follow EAFP: handle exceptions rather than checking conditions up front.
- Write Google-style docstrings for every public function and method.
- Validate untrusted input (CLI/opts, config, corpus/feature paths) at
  the boundary where it enters the code.
- Embrace idiomatic Python like comprehensions, generators, and decorators.

## Project Structure

- Don't create new packages or new files without being asked, except:
  `tests/`, `pyproject.toml`, and tool config files (ruff/pytest), which
  may be added when needed.
- Don't edit anything under `coco-caption/`; read it only when wiring
  evaluation code depends on its API.

## Quality Gates

A task is done only when all of these pass:

- `uv run ruff format` leaves the code unchanged.
- `uv run ruff check` reports no errors.
- `uv run pytest` passes, with a test added for every new non-trivial
  behaviour (branch, loop, parser, data/feature handling).

Note: ruff and pytest are not configured yet, so these gates only apply
once `pyproject.toml` has them; add them when you first need them. Keep
existing scripts runnable (`train.py`/`translate.py` import cleanly with
`uv run python <script>`) when touching shared code.

## Constraints

- Ask before adding any external dependency.
- Don't use blocking I/O inside `async` functions (none exist yet; applies
  if async code is added).
- Keep existing tests intact, and fix the code to make them pass.
- Declare a task done only after the gates pass and docstrings are
  updated.

## Ignore

Treat everything in `.gitignore` as off-limits to read or edit. On top of
that, never open:

- Secrets and `.env` files
- Large data files unrelated to the current task
- Vendored or generated code (including `coco-caption/`)
- `.ipynb_checkpoints/` and `.pi/`
