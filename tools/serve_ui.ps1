$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$port = if ($args.Count -ge 1) { [int]$args[0] } else { 8765 }

Set-Location -LiteralPath $projectRoot
python -m http.server $port --bind 127.0.0.1

