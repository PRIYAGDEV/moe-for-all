$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$exeSrc = Join-Path $repoRoot "target\release\moe-for-all.exe"
$icoSrc = Join-Path $repoRoot "crates\strata-app\assets\moe-for-all.ico"

if (-not (Test-Path $exeSrc)) {
    throw "Release binary not found at $exeSrc. Run 'cargo build --release -p strata-app --features cuda' first."
}
if (-not (Test-Path $icoSrc)) {
    throw "Icon file not found at $icoSrc. Run 'cargo test -p strata-app' first."
}

$installDir = Join-Path $env:LOCALAPPDATA "Programs\MoEForAll"
New-Item -ItemType Directory -Force -Path $installDir | Out-Null

$exeDest = Join-Path $installDir "moe-for-all.exe"
$icoDest = Join-Path $installDir "moe-for-all.ico"

Get-Process -Name "moe-for-all" -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 300

Copy-Item -Path $exeSrc -Destination $exeDest -Force
Copy-Item -Path $icoSrc -Destination $icoDest -Force

$cudaRoot = if ($env:CUDA_PATH) { $env:CUDA_PATH } else { "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8" }
$cudaBin = Join-Path $cudaRoot "bin"
$cudaDlls = @("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll", "curand64_10.dll")
$copiedDlls = 0
if (Test-Path $cudaBin) {
    foreach ($dll in $cudaDlls) {
        $dllSrc = Join-Path $cudaBin $dll
        if (Test-Path $dllSrc) {
            Copy-Item -Path $dllSrc -Destination (Join-Path $installDir $dll) -Force
            $copiedDlls++
        } else {
            Write-Warning "Optional CUDA DLL not found: $dllSrc"
        }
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
Write-Host "Installed icon:   $icoDest"
Write-Host "Copied CUDA DLLs: $copiedDlls / $($cudaDlls.Count) from $cudaBin"
Write-Host "Start Menu:       $startMenuLnk"
Write-Host "Desktop:          $desktopLnk"
