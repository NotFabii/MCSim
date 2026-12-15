param(
    [string]$Arch = "native",
    [string]$CudaDir = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
    [string]$VsDevCmd = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root "build"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null

$Nvcc = Join-Path $CudaDir "bin\nvcc.exe"
if (-not (Test-Path $Nvcc)) {
    $Nvcc = "nvcc"
}

$Inc = Join-Path $Root "include"
$SrcCuda = Join-Path $Root "src\mcsim_cuda.cu"
$SrcBench = Join-Path $Root "src\benchmark.cu"
$SrcTest = Join-Path $Root "tests\test_physics.cu"

$OutDll = Join-Path $BuildDir "mcsim_cuda.dll"
$OutLib = Join-Path $BuildDir "mcsim_cuda.lib"
$OutBench = Join-Path $BuildDir "mcsim_benchmark.exe"
$OutTest = Join-Path $BuildDir "mcsim_test_physics.exe"

$ArchFlags = if ($Arch -eq "fat") {
    "-gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 --cudart static"
} else {
    "-arch=$Arch --cudart static"
}
$Flags = "-O3 --use_fast_math -std=c++17 $ArchFlags -I`"$Inc`" -Xcompiler `"/MD /O2 /EHsc`""

$BatPath = Join-Path $BuildDir "_build.bat"
$BatContent = @"
@echo off
call "$VsDevCmd"
if errorlevel 1 exit /b 1
"$Nvcc" $Flags --shared -o "$OutDll" "$SrcCuda"
if errorlevel 1 exit /b 1
"$Nvcc" $Flags -o "$OutTest" "$SrcTest" "$OutLib"
if errorlevel 1 exit /b 1
"$Nvcc" $Flags -o "$OutBench" "$SrcBench" "$OutLib"
if errorlevel 1 exit /b 1
"@
Set-Content -Path $BatPath -Value $BatContent -Encoding ASCII

Write-Host "Building MCSim CUDA (arch=$Arch)..."
cmd /c "`"$BatPath`""
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

# Copy DLL into python package directory for zero-config import
Copy-Item $OutDll (Join-Path $Root "python\mcsim\mcsim_cuda.dll") -Force
Write-Host "Build succeeded!"
Write-Host "  DLL:       $OutDll"
Write-Host "  Tests:     $OutTest"
Write-Host "  Benchmark: $OutBench"
