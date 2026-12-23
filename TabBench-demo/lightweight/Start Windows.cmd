@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "interactive="
if "%~1"=="" set "interactive=1"
if "%~1"=="--r" if "%~2"=="" set "interactive=1"
if defined TABBENCH_SETUP_ONLY set "interactive="
pushd "%~dp0" || exit /b 1
if exist "packages\start_tabcompass.py" cd packages
set "python="
set "check=import sys,sysconfig,venv,ensurepip,ssl;sys.exit(sys.implementation.name!='cpython' or sys.maxsize<2**32 or not (3,10)<=sys.version_info[:2]<=(3,13) or bool(sysconfig.get_config_var('Py_GIL_DISABLED')))"
set "private=%LOCALAPPDATA%\TabBench"
if defined TABBENCH_HOME set "private=%TABBENCH_HOME%"
if defined TABBENCH_LAUNCH_HOME set "private=%TABBENCH_LAUNCH_HOME%"
set "portable=%private%\interpreters\python-3.12"
set "ps=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "venvPython="
set "condaPython="
if defined VIRTUAL_ENV set "venvPython=%VIRTUAL_ENV%\Scripts\python.exe"
if defined CONDA_PREFIX set "condaPython=%CONDA_PREFIX%\python.exe"
for %%P in ("%TABBENCH_PYTHON%" "%TABBENCH_WORKBENCH_PYTHON%" "%portable%\python.exe" ".venv\Scripts\python.exe" "..\.venv\Scripts\python.exe" "%LOCALAPPDATA%\TabBench\runtime\CPython\python.exe" "%venvPython%" "%condaPython%") do (
    if not "%%~P"=="" if exist "%%~P" (
        "%%~P" -I -B -c "%check%" >nul 2>&1
        if not errorlevel 1 (
            set "python=%%~P"
            goto launch
        )
    )
)
rem Ask the Python launcher only about installed versions. Never invoke Store auto-install.
set "PYLAUNCHER_ALLOW_INSTALL="
set "PYLAUNCHER_ALWAYS_INSTALL="
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
for %%V in (3.12 3.11 3.13 3.10) do (
    py -%%V -I -B -c "%check%" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -I -B "start_tabcompass.py" %*
        goto finish
    )
)
for /f "delims=" %%P in ('where.exe $PATH:python.exe $PATH:python3.exe 2^>nul ^| findstr.exe /i /v /l "\WindowsApps\python"') do (
    "%%P" -I -B -c "%check%" >nul 2>&1
    if not errorlevel 1 (
        set "python=%%P"
        goto launch
    )
)
rem Check the PEP 514 registry locations even when Python was not added to PATH.
for /f "delims=" %%P in ('powershell.exe -NoProfile -NonInteractive -Command "Get-Item 'HKCU:\SOFTWARE\Python\*\*\InstallPath','HKLM:\SOFTWARE\Python\*\*\InstallPath' -ErrorAction SilentlyContinue | ForEach-Object { if ($_.GetValue('ExecutablePath')) { $_.GetValue('ExecutablePath') } elseif ($_.GetValue('')) { Join-Path $_.GetValue('') 'python.exe' } }"') do (
    if exist "%%P" (
        "%%P" -I -B -c "%check%" >nul 2>&1
        if not errorlevel 1 (
            set "python=%%P"
            goto launch
        )
    )
)
for %%V in (312 311 313 310) do for %%P in ("%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" "%ProgramFiles%\Python%%V\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniforge3\python.exe") do (
    if exist "%%~P" (
        "%%~P" -I -B -c "%check%" >nul 2>&1
        if not errorlevel 1 (
            set "python=%%~P"
            goto launch
        )
    )
)
if exist "%portable%" goto missing
if /i "%PROCESSOR_ARCHITECTURE%"=="x86" if not defined PROCESSOR_ARCHITEW6432 goto missing
if "%TABBENCH_INSTALL_MISSING%"=="1" goto download
if "%TABBENCH_INSTALL_MISSING%"=="0" goto missing
if not defined interactive goto missing
echo Compatible Python with venv was not found.
choice /c YN /n /m "Install private Python 3.12 for TabCompass from Astral/GitHub (~22 MB)? [Y/N] "
if not "%errorlevel%"=="1" goto missing
:download
echo Downloading and verifying Python. No system installation is changed.
"%ps%" -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference='Stop'; $dest=$env:portable; if ($dest -notmatch '^[a-zA-Z]:\\' -or (Test-Path -LiteralPath $dest)) { throw 'Check the TabCompass interpreter directory.' };" ^
  "$parent=Split-Path -Parent $dest; $stage=Join-Path $parent ([Guid]::NewGuid().ToString('N')); $null=[IO.Directory]::CreateDirectory($stage);" ^
  "try { $file=Join-Path $stage 'python.tar.gz'; $url='https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.12.16+20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz';" ^
  "$curl=$env:SystemRoot+'\System32\curl.exe'; if (Test-Path -LiteralPath $curl) { & $curl --fail --proto '=https' --proto-redir '=https' --location --retry 2 --max-time 900 -o $file $url; if ($LASTEXITCODE) {throw 'Python download failed.'} } else { [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -TimeoutSec 900 -Uri $url -OutFile $file };" ^
  "$sha=[Security.Cryptography.SHA256]::Create(); $hash=[BitConverter]::ToString($sha.ComputeHash([IO.File]::ReadAllBytes($file))).Replace('-',''); $sha.Dispose(); if ($hash -ne '51ce1061f62891598a63d3adefd55d4e6381ac82f2d2dbc7fe352511789831da') {throw 'Python download checksum mismatch.'};" ^
  "& ($env:SystemRoot+'\System32\tar.exe') -xzf $file -C $stage; if ($LASTEXITCODE) {throw 'Python extraction failed.'};" ^
  "$folder=Join-Path $stage 'python'; & (Join-Path $folder 'python.exe') -I -B -c $env:check; if ($LASTEXITCODE) {throw 'Cannot run private Python.'};" ^
  "if ((Split-Path -Parent $folder) -ne $stage -or (Split-Path -Parent $dest) -ne $parent) {throw 'Unexpected installation directory.'}; [IO.Directory]::Move($folder,$dest)" ^
  "} finally { if ((Split-Path -Parent $stage) -eq $parent -and (Split-Path -Leaf $stage) -match '^[a-f0-9]{32}$') {Remove-Item -LiteralPath $stage -Recurse -Force} }"
if errorlevel 1 goto missing
set "python=%portable%\python.exe"
:launch
"%python%" -I -B "start_tabcompass.py" %*
:finish
set "code=%errorlevel%"
if not "%code%"=="0" if defined interactive pause
popd
exit /b %code%
:missing
echo Install 64-bit Python 3.10-3.13 with venv or set TABBENCH_PYTHON to python.exe.
if exist "..\START-HERE.html" if defined interactive start "" "..\START-HERE.html"
if defined interactive pause
popd
exit /b 1
