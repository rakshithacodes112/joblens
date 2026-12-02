param(
    [Parameter(Position = 0)]
    [ValidateSet("run", "seed", "test", "lint", "bench", "eval", "ext", "build-cpp")]
    [string]$Task = "run"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Ruff = Join-Path $Root ".venv\Scripts\ruff.exe"

Push-Location $Root
try {
    switch ($Task) {
        "build-cpp" { & $Py -m pip install --no-build-isolation --no-deps -e . }
        "seed"      { & $Py scripts\load_dataset.py --count 120 --reset }
        "run"       { & $Py -m uvicorn joblens.api:app --host 127.0.0.1 --port 8000 --reload }
        "test"      { & $Py -m pytest -v }
        "lint"      { & $Ruff check src tests scripts benchmarks }
        "bench"     { & $Py benchmarks\run_benchmarks.py --scales 10000 50000 100000 }
        "eval"      { & $Py benchmarks\eval_harness.py }
        "ext"       { Push-Location (Join-Path $Root "extension"); npm run typecheck; npm run build; Pop-Location }
    }
}
finally {
    Pop-Location
}
