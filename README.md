# Complete Finance Project

Seventeen Python projects cover market risk, order management, exchange
matching, pricing, portfolio optimization, treasury, surveillance, and related
financial workflows. Each numbered folder at the repository root has its own README
and test suite. [Mini Athena](17-mini-athena) brings the first 16
projects together in a local dashboard using checked-in sample data and outputs.

## Run Mini Athena

From the repository root, use Python 3.13 to set up a virtual environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r 17-mini-athena/requirements.txt
cd 17-mini-athena
python src/run.py
```

Open [Mini Athena on localhost](http://127.0.0.1:8060). Add `--build-only` to
export the dashboard to `output/platform_dashboard.html` without starting the
server. Order routing uses in-memory simulated books.

Project 10 and Mini Athena use the bundled World Money snapshot by default.
Set `WORLD_MONEY_PATH` to use exports from a local World Money workspace.

## Run all tests

From the repository root with the virtual environment active, run in Bash:

```bash
(
  requirements=()
  for manifest in [0-9][0-9]-*/requirements.txt; do
    requirements+=(-r "$manifest")
  done
  python -m pip install "${requirements[@]}" || exit 1

  status=0
  for suite in [0-9][0-9]-*/tests; do
    (cd "${suite%/tests}" && python -m pytest -q tests) || status=1
  done
  exit "$status"
)
```

GitHub Actions runs each project suite on pushes and pull requests.
