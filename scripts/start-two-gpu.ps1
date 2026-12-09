<#
.SYNOPSIS
    Start OSM Desktop (dev build) using two big NVIDIA GPUs.

.DESCRIPTION
    Finds the NVIDIA cards with at least -MinMemoryGB of memory, in PCI bus order, and shows
    the first two to the app. The first runs the video model; the second runs the text
    encoder and the video/audio decoders (see backend/inference/helper_gpu.py). Smaller
    cards, such as a 12 GB one, are left out.

    With only one big card, or with -SingleGpu, the app runs on one card as before.

.EXAMPLE
    .\scripts\start-two-gpu.ps1 -DataDir H:\OSM-Desktop-Data
#>
param(
    # Where OSM Desktop keeps settings, assets and logs. Empty = the app's default folder.
    [string]$DataDir = $env:OSM_DESKTOP_DATA_DIR,
    # uv's package cache, when it should not live on the system drive.
    [string]$UvCacheDir = $env:UV_CACHE_DIR,
    # Smallest card that may take part. The text encoder alone needs about 12 GB.
    [int]$MinMemoryGB = 20,
    # Use only the first big card.
    [switch]$SingleGpu
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

function Exit-Launch([string]$Message) {
    Write-Host $Message -ForegroundColor Red
    exit 1
}

if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    Exit-Launch 'nvidia-smi was not found. Install the NVIDIA driver, or start the app with "pnpm dev".'
}

$cards = @(nvidia-smi --query-gpu=index,uuid,memory.total,name --format=csv,noheader,nounits | ForEach-Object {
    $fields = $_ -split ',\s*'
    [pscustomobject]@{
        Index    = [int]$fields[0]
        Uuid     = $fields[1].Trim()
        MemoryMB = [int]$fields[2]
        Name     = $fields[3].Trim()
    }
})
$big = @($cards | Where-Object { $_.MemoryMB -ge $MinMemoryGB * 1024 } | Sort-Object Index)
if ($big.Count -eq 0) {
    Exit-Launch "No NVIDIA GPU with at least $MinMemoryGB GB was found."
}

if ($SingleGpu) {
    $use = @($big[0])
} elseif ($big.Count -lt 2) {
    Write-Warning "Only one GPU has $MinMemoryGB GB or more; running on one card."
    $use = @($big[0])
} else {
    $use = @($big[0], $big[1])
}

# The app's CUDA index 0 is the first card listed here, so the video model lands on it.
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
$env:CUDA_VISIBLE_DEVICES = ($use | ForEach-Object { $_.Uuid }) -join ','
Remove-Item Env:OSM_HELPER_GPU -ErrorAction SilentlyContinue

Write-Host "Video model:              GPU $($use[0].Index) $($use[0].Name)"
if ($use.Count -gt 1) {
    Write-Host "Text encoder + decoders:  GPU $($use[1].Index) $($use[1].Name)"
}
foreach ($card in $cards | Where-Object { $use.Uuid -notcontains $_.Uuid }) {
    Write-Host "Not used:                 GPU $($card.Index) $($card.Name)"
}

if ($DataDir) { $env:OSM_DESKTOP_DATA_DIR = $DataDir }
if ($UvCacheDir) { $env:UV_CACHE_DIR = $UvCacheDir }

if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
    $npmBin = Join-Path $env:APPDATA 'npm'
    if (Test-Path $npmBin) { $env:Path = "$npmBin;$env:Path" }
}
if (-not (Get-Command pnpm -ErrorAction SilentlyContinue)) {
    Exit-Launch 'pnpm was not found. Run scripts\setup-dev.ps1 first.'
}

# The backend's port is fixed; a second copy would fail to start.
$busy = Get-NetTCPConnection -LocalPort 41964 -State Listen -ErrorAction SilentlyContinue
if ($busy) {
    Exit-Launch 'OSM Desktop is already running (port 41964 is in use). Close it first.'
}

Set-Location $repo
pnpm dev
