$ErrorActionPreference = 'Stop'

function Invoke-Step([scriptblock]$Command) {
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code $LASTEXITCODE`: $Command"
    }
}

Push-Location (Split-Path -Parent $PSScriptRoot)
$workers = @()
try {
    Invoke-Step { docker compose -f deploy/compose.dev.yml up --wait }
    if (-not $env:KNOWFORGE_LLM_BASE_URL) {
        Invoke-Step { docker compose -f deploy/compose.model.yml up -d }
    }
    Invoke-Step { uv sync --locked }
    Invoke-Step { uv run --locked alembic upgrade head }
    Invoke-Step { uv run --locked python -X utf8 -m backend.app.ingestion.cli examples/ax100-troubleshooting.md | Out-Null }
    Invoke-Step { uv run --locked python -X utf8 -m backend.app.ingestion.seed_demo }
    Invoke-Step { uv run --locked python -X utf8 -m backend.app.ingestion.index_embeddings }
    Invoke-Step { npm.cmd --prefix frontend ci }
    Invoke-Step { npm.cmd --prefix frontend run build }
    $uvPath = (Get-Command uv.exe -CommandType Application).Source
    $modules = @('ingest_worker')
    if ($env:KNOWFORGE_AGENT_EXTENSIONS -eq 'on') { $modules += 'eval_worker' }
    foreach ($module in $modules) {
        $workers += Start-Job -Name "KnowForge-$module" -ArgumentList (Get-Location).Path, $uvPath, "backend.app.workers.$module" -ScriptBlock {
            param($workspace, $uv, $workerModule)
            Set-Location -LiteralPath $workspace
            & $uv run --locked python -m $workerModule
        }
    }
    Invoke-Step { uv run --locked uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --no-access-log }
} finally {
    if ($workers.Count -gt 0) {
        Stop-Job -Job $workers
        Receive-Job -Job $workers -ErrorAction Continue
        Remove-Job -Job $workers
    }
    Pop-Location
}
