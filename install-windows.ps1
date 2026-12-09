$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

$portableExe = Join-Path $scriptRoot "moe-for-all.exe"
$repoExe     = Join-Path $scriptRoot "target\release\moe-for-all.exe"
$exeSrc = if (Test-Path $portableExe) { $portableExe } else { $repoExe }

$portableBench = Join-Path $scriptRoot "qwen4-bench.exe"
$repoBench     = Join-Path $scriptRoot "target\release\qwen4-bench.exe"
$benchSrc = if (Test-Path $portableBench) { $portableBench } elseif (Test-Path $repoBench) { $repoBench } else { $null }

$portableIco = Join-Path $scriptRoot "moe-for-all.ico"
$repoIco     = Join-Path $scriptRoot "crates\strata-app\assets\moe-for-all.ico"
$icoSrc = if (Test-Path $portableIco) { $portableIco } else { $repoIco }

if (-not (Test-Path $exeSrc)) {
    throw "Release binary not found at '$portableExe' or '$repoExe'. Download a release archive or run 'cargo build --release -p strata-app' first."
}
if (-not (Test-Path $icoSrc)) {
    throw "Icon file not found at '$portableIco' or '$repoIco'."
}

$installDir = Join-Path $env:LOCALAPPDATA "Programs\MoEForAll"
New-Item -ItemType Directory -Force -Path $installDir | Out-Null

$exeDest = Join-Path $installDir "moe-for-all.exe"
$icoDest = Join-Path $installDir "moe-for-all.ico"

Get-Process -Name "moe-for-all" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

Copy-Item -Path $exeSrc -Destination $exeDest -Force
Copy-Item -Path $icoSrc -Destination $icoDest -Force
if ($benchSrc) {
    Copy-Item -Path $benchSrc -Destination (Join-Path $installDir "qwen4-bench.exe") -Force
}

$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" }
$cudaBin = Join-Path $cudaRoot "bin"
$cudaDlls = @("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "curand64_10.dll")
$copiedDlls = 0
$hasCudaBin = Test-Path $cudaBin

foreach ($dll in $cudaDlls) {
    $localDll = Join-Path $scriptRoot $dll
    $cudaDll  = Join-Path $cudaBin $dll
    if (Test-Path $localDll) {
        Copy-Item -Path $localDll -Destination (Join-Path $installDir $dll) -Force
        $copiedDlls++
    } elseif ($hasCudaBin -and (Test-Path $cudaDll)) {
        Copy-Item -Path $cudaDll -Destination (Join-Path $installDir $dll) -Force
        $copiedDlls++
    }
}

$startMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
New-Item -ItemType Directory -Force -Path $startMenuDir | Out-Null
$startMenuLnk = Join-Path $startMenuDir "MOE FOR ALL.lnk"
$desktopLnk = Join-Path $env:USERPROFILE "Desktop\MOE FOR ALL.lnk"

$shell = New-Object -ComObject WScript.Shell
foreach ($lnkPath in @($startMenuLnk, $desktopLnk)) {
    $sc = $shell.CreateShortcut($lnkPath)
    $sc.TargetPath = $exeDest
    $sc.WorkingDirectory = $installDir
    $sc.IconLocation = "$icoDest,0"
    $sc.Description = "MOE FOR ALL — Native Rust Multi-Model LLM Studio"
    $sc.Save()
}

Write-Host "Installed binary: $exeDest"
if ($benchSrc) {
    Write-Host "Installed CLI:    $(Join-Path $installDir 'qwen4-bench.exe')"
}
Write-Host "Installed icon:   $icoDest"
if ($copiedDlls -gt 0) {
    Write-Host "CUDA DLLs ready:  $copiedDlls / $($cudaDlls.Count)"
} else {
    Write-Host "CUDA Toolkit not detected (or DLLs skipped); installed CPU-portable build."
}
Write-Host "Start Menu:       $startMenuLnk"
Write-Host "Desktop:          $desktopLnk"
