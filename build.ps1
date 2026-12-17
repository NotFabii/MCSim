param(
    [ValidateSet("all", "pvp", "world")]
    [string]$Mode = "all",
    [string]$Arch = "native",
    [switch]$Force,
    [string]$CudaDir = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
    [string]$VsDevCmd = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildDir = Join-Path $Root "build"
$PyDir = Join-Path $Root "python\mcsim"
New-Item -ItemType Directory -Force -Path $BuildDir | Out-Null
New-Item -ItemType Directory -Force -Path $PyDir | Out-Null

$Nvcc = Join-Path $CudaDir "bin\nvcc.exe"
if (-not (Test-Path $Nvcc)) {
    $Nvcc = "nvcc"
}

$Inc = Join-Path $Root "include"
$ArchFlags = if ($Arch -eq "fat") {
    "-gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 --cudart static"
} else {
    "-arch=$Arch --cudart static"
}

$PvpFlags   = "-O3 --use_fast_math -std=c++17 $ArchFlags -I`"$Inc`" -Xcompiler `"/MD /O2 /EHsc`""
$WorldFlags = "-O2 --use_fast_math -std=c++17 $ArchFlags -I`"$Inc`" -Xcompiler `"/MD /O2 /EHsc /bigobj`""
$NRFlags    = "-O2 -std=c++17 $ArchFlags -I`"$Inc`" -Xcompiler `"/MD /O2 /EHsc /bigobj`""

$Lines = @(
    "@echo off",
    "call `"$VsDevCmd`"",
    "if errorlevel 1 exit /b 1"
)

$BuildPvp   = ($Mode -eq "all" -or $Mode -eq "pvp")
$BuildWorld = ($Mode -eq "all" -or $Mode -eq "world")

if ($BuildPvp) {
    $SrcCuda  = Join-Path $Root "src\mcsim_cuda.cu"
    $SrcBench = Join-Path $Root "src\benchmark.cu"
    $SrcTest  = Join-Path $Root "tests\test_physics.cu"
    $OutDll   = Join-Path $BuildDir "mcsim_cuda.dll"
    $OutLib   = Join-Path $BuildDir "mcsim_cuda.lib"
    $OutBench = Join-Path $BuildDir "mcsim_benchmark.exe"
    $OutTest  = Join-Path $BuildDir "mcsim_test_physics.exe"

    $Lines += @(
        "echo [MCSim] Building Mode 1: PvP Arena CUDA Engine...",
        "`"$Nvcc`" $PvpFlags --shared -o `"$OutDll`" `"$SrcCuda`"",
        "if errorlevel 1 exit /b 1",
        "`"$Nvcc`" $PvpFlags -o `"$OutTest`" `"$SrcTest`" `"$OutLib`"",
        "if errorlevel 1 exit /b 1",
        "`"$Nvcc`" $PvpFlags -o `"$OutBench`" `"$SrcBench`" `"$OutLib`"",
        "if errorlevel 1 exit /b 1"
    )
}

if ($BuildWorld) {
    $SrcReg    = Join-Path $Root "src\world\generated_registries.cpp"
    $SrcWCuda  = Join-Path $Root "src\world\mccuda.cu"
    $SrcNR     = Join-Path $Root "src\world\worldgen_noiserouter.cu"
    $SrcWBench = Join-Path $Root "src\world\benchmark_world.cu"
    $SrcWTest  = Join-Path $Root "tests\test_world.cu"
    $ObjReg    = Join-Path $BuildDir "generated_registries.obj"
    $ObjNR     = Join-Path $BuildDir "worldgen_noiserouter.obj"
    $OutWDll   = Join-Path $BuildDir "mccuda.dll"
    $OutWLib   = Join-Path $BuildDir "mccuda.lib"
    $OutWBench = Join-Path $BuildDir "mccuda_benchmark.exe"
    $OutWTest  = Join-Path $BuildDir "mccuda_test.exe"

    $Lines += @("echo [MCSim] Building Mode 2: Full-World CUDA-Port Engine...")
    $NeedReg = $Force -or (-not (Test-Path $ObjReg)) -or ((Get-Item $SrcReg).LastWriteTime -gt (Get-Item $ObjReg).LastWriteTime)
    $NeedNR  = $Force -or (-not (Test-Path $ObjNR))  -or ((Get-Item $SrcNR).LastWriteTime  -gt (Get-Item $ObjNR).LastWriteTime)
    if ($NeedReg) {
        $Lines += @(
            "cl /nologo /c /MD /O2 /EHsc /std:c++17 /bigobj /I`"$Inc`" `"$SrcReg`" /Fo`"$ObjReg`"",
            "if errorlevel 1 exit /b 1"
        )
    } else {
        $Lines += @("echo [MCSim] Reusing up-to-date generated_registries.obj")
    }
    if ($NeedNR) {
        $Lines += @(
            "`"$Nvcc`" $NRFlags -c -o `"$ObjNR`" `"$SrcNR`"",
            "if errorlevel 1 exit /b 1"
        )
    } else {
        $Lines += @("echo [MCSim] Reusing up-to-date worldgen_noiserouter.obj")
    }
    $Lines += @(
        "`"$Nvcc`" $WorldFlags --shared -o `"$OutWDll`" `"$SrcWCuda`" `"$ObjNR`" `"$ObjReg`"",
        "if errorlevel 1 exit /b 1",
        "`"$Nvcc`" $WorldFlags -o `"$OutWTest`" `"$SrcWTest`" `"$ObjReg`" `"$OutWLib`"",
        "if errorlevel 1 exit /b 1",
        "`"$Nvcc`" $WorldFlags -o `"$OutWBench`" `"$SrcWBench`" `"$OutWLib`"",
        "if errorlevel 1 exit /b 1"
    )
}

$BatPath = Join-Path $BuildDir "_build.bat"
Set-Content -Path $BatPath -Value ($Lines -join "`r`n") -Encoding ASCII

Write-Host "Building MCSim Two-Mode Simulator (mode=$Mode, arch=$Arch)..."
cmd /c "`"$BatPath`""
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

if ($BuildPvp) {
    Copy-Item (Join-Path $BuildDir "mcsim_cuda.dll") (Join-Path $PyDir "mcsim_cuda.dll") -Force
}
if ($BuildWorld) {
    Copy-Item (Join-Path $BuildDir "mccuda.dll") (Join-Path $PyDir "mccuda.dll") -Force
}

Write-Host "Build succeeded (mode=$Mode)!"
