<#
.SYNOPSIS
  Opens the Qwen4 panel: the llama.cpp chat UI with one model, nothing loaded at start, and controls for the
  load settings (context, KV type, VRAM margin, n-gram table, mmap, MTP, slots, experts in RAM), plus Load / Unload.
.DESCRIPTION
  Runs qwen4_panel.py (Python 3.13, standard library only). It starts llama-server in router mode on
  -RouterPort (chat UI) and the panel on -PanelPort, then opens the panel in the browser.
  Ctrl-C in this window unloads the model and stops everything.
#>
param(
  [string]$ModelDir = "C:\models\Qwen4-29B-A3B-Pruned-GGUF",
  [string]$Tag = "Qwen4-29B-A3B-Pruned",
  [string]$Level = "IQ1_M",
  [string]$Engram = "IQ4_NL",
  [string]$LlamaDir = "C:\llama.cpp",
  [int]$RouterPort = 8080,
  [int]$PanelPort = 8079,
  [switch]$NoBrowser
)
# Already running (e.g. a second double-click): just show it
try {
  $null = Invoke-RestMethod "http://127.0.0.1:$PanelPort/api/state" -TimeoutSec 3
  Write-Host "Panel already running: http://localhost:$PanelPort"
  if (-not $NoBrowser) { Start-Process "http://localhost:$PanelPort" }
  exit 0
} catch { }

$py = Join-Path $PSScriptRoot "qwen4_panel.py"
$extra = @()
if ($NoBrowser) { $extra += "--no-browser" }
& py -3.13 -I -u $py --model-dir $ModelDir --tag $Tag --level $Level --engram $Engram --llama-dir $LlamaDir `
  --router-port $RouterPort --panel-port $PanelPort $extra
