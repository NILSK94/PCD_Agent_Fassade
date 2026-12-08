$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (-not (Test-Path $vswhere)) { throw 'Visual Studio with C++ build tools was not found.' }
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $install) { throw 'Visual Studio with C++ build tools was not found.' }
$setup = Join-Path $install 'VC\Auxiliary\Build\vcvars64.bat'
$source = Join-Path $repo 'scanbim\evaluation\c2m_native.cpp'
$output = Join-Path $repo 'build\c2m'
New-Item -ItemType Directory -Force $output | Out-Null
Push-Location $output
try {
    # cmd is needed to keep the compiler environment set by vcvars64.bat.
    $command = 'call "{0}" && cl /nologo /std:c++17 /O2 /EHsc /openmp /LD "{1}" /link /OUT:c2m_native.dll' -f $setup, $source
    & cmd.exe /d /c $command
    if ($LASTEXITCODE -ne 0) { throw 'C2M accelerator compilation failed.' }
} finally {
    Pop-Location
}
