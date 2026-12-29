# Use the existing project database after a workspace move. Never reset its password or volumes.
[CmdletBinding()]
param([switch]$CheckOnly, [switch]$Rebuild, [switch]$AllowIndexChange)
$ErrorActionPreference = "Stop"
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
$previous = [Environment]::GetEnvironmentVariable("MYSQL_PASSWORD", "Process")
try {
    $id = docker compose ps -q mysql
    if ($LASTEXITCODE -ne 0 -or @($id).Count -ne 1 -or -not $id) {
        throw "Start the existing project MySQL container first."
    }
    $cfg = docker compose config --format json | ConvertFrom-Json
    # Compare against the previous API container even if it is stopped.
    $api = docker compose ps -a -q api
    if ($LASTEXITCODE -ne 0) { throw "Cannot identify existing API service." }
    if ($api -and -not $AllowIndexChange) {
        $old = (docker inspect $api | ConvertFrom-Json)[0].Config.Env
        foreach ($name in @("RAG_COLLECTION_NAME", "RAG_PDF_PARSER_BACKEND", "RAG_EMBEDDING_MODEL")) {
            $entry = @($old | Where-Object { $_.StartsWith($name + "=") })
            if ($entry.Count -eq 1 -and ($entry[0] -split "=", 2)[1] -cne $cfg.services.api.environment.$name) {
                throw "$name differs from the previous API. Restore the original setting or use -AllowIndexChange for an intentional migration."
            }
        }
    }
    $runtime = (docker inspect $id | ConvertFrom-Json)[0].Config
    if ($runtime.Labels.'com.docker.compose.project' -ne $cfg.name -or
        $runtime.Labels.'com.docker.compose.service' -ne 'mysql') {
        throw "Unexpected project database."
    }
    foreach ($key in @("MYSQL_DATABASE", "MYSQL_USER", "MYSQL_PASSWORD")) {
        $field = @($runtime.Env | Where-Object { $_.StartsWith($key + "=") })
        if ($field.Count -ne 1) { throw "Missing database setting." }
        $value = ($field[0] -split "=", 2)[1]
        if (-not $value) { throw "Empty database setting." }
        if ($key -eq "MYSQL_PASSWORD") {
            $env:MYSQL_PASSWORD = $value
        } elseif ($value -cne $cfg.services.mysql.environment.$key) {
            throw "Database name or username differs from the running service."
        }
    }
    docker compose config --quiet
    if ($LASTEXITCODE -ne 0) { throw "Invalid compose configuration." }
    if ($CheckOnly) { Write-Output "Local compose configuration validated."; return }
    if ($Rebuild) {
        docker compose build api
        if ($LASTEXITCODE -ne 0) { throw "Image build failed." }
    }
    docker compose up -d --no-deps --no-build --wait --wait-timeout 150 api worker ui
    if ($LASTEXITCODE -ne 0) { throw "Application services did not become ready." }
} finally {
    if ($null -eq $previous) {
        Remove-Item -LiteralPath Env:MYSQL_PASSWORD -ErrorAction SilentlyContinue
    } else {
        $env:MYSQL_PASSWORD = $previous
    }
    Pop-Location
}
