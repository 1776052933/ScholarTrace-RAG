param(
    [string]$QwenRoot = 'F:\qwen',
    [int]$Port = 18510,
    [switch]$AnswerModelOnly,
    [string]$ResearchDataDir
)

$ErrorActionPreference = 'Stop'
$defaultModelFile = 'Qwen3-4B-Q4_K_M.gguf'
$modelFile = $defaultModelFile
$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $ResearchDataDir) {
    $ResearchDataDir = if ($env:SCHOLARTRACE_DATA_DIR) { $env:SCHOLARTRACE_DATA_DIR } else { Join-Path $repoRoot 'data\m2' }
}
if (-not [System.IO.Path]::IsPathRooted($ResearchDataDir)) {
    $ResearchDataDir = Join-Path $repoRoot $ResearchDataDir
}
$profileFile = Join-Path $ResearchDataDir 'private\research_models.json'
if (Test-Path -LiteralPath $profileFile -PathType Leaf) {
    $profile = Get-Content -LiteralPath $profileFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($profile.'local-qwen'.file) { $modelFile = [string]$profile.'local-qwen'.file }
}
$modelRoot = if ($env:SCHOLARTRACE_LOCAL_MODELS_DIR) { $env:SCHOLARTRACE_LOCAL_MODELS_DIR } else { Join-Path $QwenRoot 'models' }
if (-not [System.IO.Path]::IsPathRooted($modelRoot)) { $modelRoot = Join-Path $repoRoot $modelRoot }
$modelRoot = [System.IO.Path]::GetFullPath($modelRoot).TrimEnd('\', '/')
$model = [System.IO.Path]::GetFullPath((Join-Path $modelRoot $modelFile))
if ([System.IO.Path]::IsPathRooted($modelFile) -or -not $model.StartsWith($modelRoot + '\', [StringComparison]::OrdinalIgnoreCase) -or
    [System.IO.Path]::GetExtension($model) -ine '.gguf') {
    throw 'The configured local model must be a GGUF file inside the trusted model folder.'
}
$runtime = Join-Path $QwenRoot 'runtime\llama-b11784'
$server = Join-Path $runtime 'llama-server.exe'
$keyFile = Join-Path $QwenRoot 'local_api_key.txt'
$logDir = Join-Path $QwenRoot 'logs'
$alias = 'qwen3-4b-local'
if ($modelFile -ine $defaultModelFile) {
    $fingerprint = [System.Security.Cryptography.SHA256]::Create()
    try {
        $nameBytes = [System.Text.Encoding]::UTF8.GetBytes($modelFile.Replace('\','/').ToLowerInvariant())
        $alias = 'scholartrace-local-' + [BitConverter]::ToString($fingerprint.ComputeHash($nameBytes)).Replace('-', '').ToLowerInvariant().Substring(0,12)
    } finally { $fingerprint.Dispose() }
}

foreach ($file in @($model, $server)) {
    if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
        throw "Required Qwen file is missing: $file"
    }
}
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
if (-not (Test-Path -LiteralPath $keyFile -PathType Leaf)) {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
    $secret = [BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant()
    [System.IO.File]::WriteAllText($keyFile, $secret + [Environment]::NewLine)
}
$secret = ([System.IO.File]::ReadAllText($keyFile)).Trim()
if (-not $secret) { throw "Local Qwen API key file is empty: $keyFile" }

$env:LOCAL_QWEN_API_KEY = $secret
$env:LOCAL_QWEN_BASE_URL = "http://127.0.0.1:$Port/v1"
$env:SCHOLARTRACE_QWEN_DOCKER_URL = "http://host.docker.internal:$Port/v1"
if (-not $AnswerModelOnly) {
    # Preserve the existing workflow-wide override for legacy callers.
    if (-not $env:SINGLE_PAPER_DEEPSEEK_API_KEY -and $env:DEEPSEEK_API_KEY -and
        (-not $env:DEEPSEEK_BASE_URL -or $env:DEEPSEEK_BASE_URL -match '^https://api\.deepseek\.com(?:/|$)')) {
        $env:SINGLE_PAPER_DEEPSEEK_API_KEY = $env:DEEPSEEK_API_KEY
    }
    $env:DEEPSEEK_API_KEY = $secret
    $env:DEEPSEEK_MODEL = $alias
    $env:DEEPSEEK_BASE_URL = $env:LOCAL_QWEN_BASE_URL
    $env:DEEPSEEK_TIMEOUT = '180'
}
$bypass = @('localhost', '127.0.0.1', 'host.docker.internal')
$existingBypass = @($env:NO_PROXY, $env:no_proxy) -join ','
$env:NO_PROXY = ((($existingBypass -split ',') + $bypass) |
    Where-Object { $_.Trim() } | ForEach-Object { $_.Trim() } | Select-Object -Unique) -join ','
$env:no_proxy = $env:NO_PROXY

$baseUrl = "http://127.0.0.1:$Port"
function Get-LocalModels {
    try {
        return Invoke-RestMethod -Uri "$baseUrl/v1/models" -Headers @{ Authorization = "Bearer $secret" } -TimeoutSec 2
    } catch { return $null }
}

$models = Get-LocalModels
if ($models) {
    if (@($models.data.id) -notcontains $alias) {
        throw "Port $Port is serving a different model. Stop that service first."
    }
    Write-Output "Qwen is already available at $baseUrl/v1"
    return
}

$arguments = @(
    '--model', $model, '--alias', $(if ($alias -eq 'qwen3-4b-local') { $alias } else { "$alias,qwen3-4b-local" }),
    '--host', '127.0.0.1', '--port', [string]$Port,
    '--ctx-size', '8192', '--n-gpu-layers', '99', '--parallel', '1',
    '--reasoning', 'off', '--temp', '0', '--api-key-file', $keyFile
)
$process = Start-Process -FilePath $server -ArgumentList $arguments -WorkingDirectory $runtime `
    -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir 'server.out.log') `
    -RedirectStandardError (Join-Path $logDir 'server.err.log') -PassThru
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    Start-Sleep -Seconds 1
    if ($process.HasExited) {
        throw "Qwen server exited during startup; inspect $logDir\server.err.log"
    }
    $models = Get-LocalModels
    if ($models -and @($models.data.id) -contains $alias) {
        Write-Output "Qwen is ready at $baseUrl/v1 (PID $($process.Id))"
        return
    }
}
throw "Qwen server did not become ready; inspect $logDir\server.err.log"
