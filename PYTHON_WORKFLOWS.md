# Python dependency workflows for FastAPI on Linux

Choose one workflow per project. For a new project, create a directory and enter it. For an existing project, start from its root directory.

```sh
mkdir fastapi-demo
cd fastapi-demo
```

The examples use Python 3.12. Save this minimal app as `main.py` if you are starting from scratch.

```python
from fastapi import FastAPI

app = FastAPI()


@app.get("/")
def read_root():
    return {"status": "ok"}
```

## Linux prerequisites

On Ubuntu 24.04, install Python 3.12 and virtual environment support.

```sh
sudo apt update
sudo apt install python3.12 python3.12-venv
```

For the uv or Pipenv workflows, install `pipx` and add its executable directory to your shell's PATH.

```sh
sudo apt install pipx
pipx ensurepath
```

Open a new terminal after running `pipx ensurepath`. On other distributions, use your package manager to install the equivalent packages.

## 1. uv and .venv

### Set up

For a new project, initialize it and add FastAPI. uv creates `.venv` and installs the dependencies when you run `uv add`.

```sh
pipx install uv
uv init --python 3.12
uv add 'fastapi[standard]'
```

For an existing uv project, run `uv sync --locked` from the directory containing `pyproject.toml` and `uv.lock`. Commit both files to share the dependency setup.

### Run

```sh
uv run fastapi dev main.py
```

`uv run` uses the project's environment without requiring shell activation.

### Manage dependencies

- Add an app dependency with `uv add httpx`.
- Add a development dependency with `uv add --dev pytest`.
- Remove a dependency with `uv remove httpx`.
- Upgrade FastAPI within the declared constraints with `uv sync --upgrade-package fastapi`.
- Inspect the dependency tree with `uv tree`.
- Run tests with `uv run pytest` once your project has tests.

## 2. Python venv and pip

### Set up

For a new project, list your direct dependencies in `requirements.txt`. This example installs FastAPI with its CLI.

```text
fastapi[standard]
```

Create the environment and install the requirements. If your project already has a `requirements.txt`, use that file.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### Run

```sh
.venv/bin/fastapi dev main.py
```

Activation is optional. Run `source .venv/bin/activate` to use plain `python` and `fastapi` in the current Bash session. Run `deactivate` when finished.

### Manage dependencies

- Add a dependency by listing it in `requirements.txt` and rerunning `.venv/bin/python -m pip install -r requirements.txt`.
- For development dependencies, create `requirements-dev.txt` with `-r requirements.txt` on the first line and `pytest` on the next. Install it with `.venv/bin/python -m pip install -r requirements-dev.txt`.
- Remove a dependency by deleting its entry and running `.venv/bin/python -m pip uninstall httpx` if no remaining dependency needs it. To rebuild a clean environment, create a fresh venv and install from the updated requirements file.
- Upgrade FastAPI with `.venv/bin/python -m pip install --upgrade 'fastapi[standard]'`. If your requirements file pins FastAPI, change the pin and reinstall from the file so a fresh setup uses the same version.
- List installed packages with `.venv/bin/python -m pip list`.
- Run tests with `.venv/bin/python -m pytest` once pytest is installed and your project has tests.

Commit the requirements files to share the dependency setup.

## 3. Pipenv and the FastAPI CLI

### Set up

For a new project, tell Pipenv which Python version to use and add FastAPI. Pipenv creates a virtual environment and records dependencies in `Pipfile` and `Pipfile.lock`.

```sh
pipx install pipenv
pipenv --python 3.12
pipenv install 'fastapi[standard]'
```

For an existing project with a `Pipfile.lock`, run `pipenv sync --dev` to install the locked app and development dependencies. If the project only has a `Pipfile`, run `pipenv install --dev` to install the dependencies and generate the lockfile. Commit both files.

### Run

```sh
pipenv run fastapi dev main.py
```

`pipenv run` launches commands inside the selected environment without activating it in your current shell. Pipenv can reuse an existing project-local `.venv`.

### Manage dependencies

- Add an app dependency with `pipenv install httpx`.
- Add a development dependency with `pipenv install --dev pytest`.
- Remove a dependency with `pipenv uninstall httpx`.
- Upgrade FastAPI within the declared constraints with `pipenv update fastapi`.
- Inspect the dependency tree with `pipenv graph`.
- Check the environment path with `pipenv --venv`.
- Run tests with `pipenv run pytest` once your project has tests.

## Running the app

Each `fastapi dev` command starts a development server with auto-reload. Open `http://127.0.0.1:8000/docs` for the interactive API docs. For production mode, replace `fastapi dev main.py` with `fastapi run main.py` in the command for your workflow.

Keep virtual environment directories such as `.venv/` out of Git. Create a fresh environment on each machine using the dependency files for your chosen workflow.

See the [Pipenv command reference](https://pipenv.pypa.io/en/stable/commands.html) and [FastAPI CLI documentation](https://fastapi.tiangolo.com/fastapi-cli/).
