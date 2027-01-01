param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000,
    [string]$LogLevel = "WARNING",
    [switch]$Foreground
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$py = "python"
$argsList = @("-m", "mcpcore", "--transport", "streamable-http", "--host", $BindHost, "--port", "$Port", "--log-level", $LogLevel)

if ($Foreground) {
    Write-Host "前台模式启动 Hybrid Energy Analysis MCP (http://${BindHost}:${Port}/mcp, alias /api/mcp)..." -ForegroundColor Cyan
    & $py @argsList
    exit $LASTEXITCODE
}

$logDir = Join-Path $PSScriptRoot "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stdoutLog = Join-Path $logDir "analysis_mcp.stdout.log"
$stderrLog = Join-Path $logDir "analysis_mcp.stderr.log"
$pidFile = Join-Path $logDir "analysis_mcp.pid"

$proc = Start-Process -FilePath $py -ArgumentList $argsList -WorkingDirectory $PSScriptRoot `
    -RedirectStandardOutput $stdoutLog -RedirectStandardError $stderrLog -WindowStyle Hidden -PassThru
Set-Content -LiteralPath $pidFile -Value "$($proc.Id)" -Encoding ASCII
Write-Host "已后台启动 Hybrid Energy Analysis MCP (PID=$($proc.Id)) -> http://${BindHost}:${Port}/mcp (alias /api/mcp)" -ForegroundColor Green
