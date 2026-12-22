@echo off
setlocal EnableExtensions DisableDelayedExpansion
rem Windows x64. All installations stay in .ultraprot under this package.
pushd "%~dp0" || exit /b 1
if /i "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto :initialize
if /i "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto :initialize
echo [Error] This launcher requires Windows x64. 1>&2
goto :failed

:initialize
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "VIRTUAL_ENV="
set "CONDA_PREFIX="
set "UV_PYTHON="
set "UV_PROJECT_ENVIRONMENT="
set "UV_NO_CONFIG=1"
set "UV_NO_PROGRESS=1"
set "UV_HTTP_TIMEOUT=180"
set "UV_HTTP_RETRIES=5"
set "UV_PYTHON_BIN_DIR=%CD%\.ultraprot\bin"
set "UV_CACHE_DIR=%CD%\.ultraprot\cache"
set "UV_PYTHON_INSTALL_DIR=%CD%\.ultraprot\python"
set "UV_EXE=%CD%\.ultraprot\uv.exe"
set "BOOT_PY=%CD%\.ultraprot\bootstrap\Scripts\python.exe"
for %%A in (%*) do (
    if /i "%%~A"=="--offline" set "UV_OFFLINE=1"
    if /i "%%~A"=="--help" goto :usage
    if /i "%%~A"=="-h" goto :usage
)
set "ULTRAPROT_START="
for /f %%T in ('powershell.exe -NoLogo -NoProfile -NonInteractive -Command "[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()"') do set "ULTRAPROT_START=%%T"
if not exist ".ultraprot\" (
    mkdir ".ultraprot"
    if errorlevel 1 goto :failed
)
if exist "%UV_EXE%" goto :check_uv
if /i "%UV_OFFLINE%"=="true" goto :offline
if "%UV_OFFLINE%"=="1" goto :offline

rem Pin both the wheel from PyPI and the executable reported in its RECORD.
echo [Setup] Downloading uv 0.11.11 for Windows x64...
set "WHEEL_URL=https://files.pythonhosted.org/packages/30/5f/db34b840f8d86833ef810de8150fc9ce01a03c779393e08eadbcc4c010d5/uv-0.11.11-py3-none-win_amd64.whl"
set "WHEEL_SHA=36412b13f6287304789abdf40122d268cee548fce3573e07d148a29370181421"
set "WHEEL=%CD%\.ultraprot\uv-%RANDOM%-%RANDOM%.whl"
curl.exe -q --proto "=https" --proto-redir "=https" -fsSL --retry 3 --connect-timeout 25 --max-time 600 --output "%WHEEL%" "%WHEEL_URL%"
if errorlevel 1 goto :download_failed
powershell.exe -NoLogo -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "if ((Get-FileHash -LiteralPath $env:WHEEL -Algorithm SHA256).Hash -ne $env:WHEEL_SHA) { throw 'uv wheel checksum mismatch' };" ^
  "Add-Type -AssemblyName System.IO.Compression.FileSystem;" ^
  "$zip = [IO.Compression.ZipFile]::OpenRead($env:WHEEL);" ^
  "try { $entry = $zip.GetEntry('uv-0.11.11.data/scripts/uv.exe');" ^
  "[IO.Compression.ZipFileExtensions]::ExtractToFile($entry, ($env:WHEEL + '.exe')) } finally { $zip.Dispose() };" ^
  "[IO.File]::Move(($env:WHEEL + '.exe'), $env:UV_EXE)"
if errorlevel 1 goto :download_failed
del /q "%WHEEL%"

:check_uv
powershell.exe -NoLogo -NoProfile -NonInteractive -Command ^
  "$ErrorActionPreference = 'Stop';" ^
  "if ((Get-FileHash -LiteralPath $env:UV_EXE -Algorithm SHA256).Hash -ne 'b1645e948603c12dd741987d0c072471195e18dd299b42334477ceac694f0af8') { throw 'uv executable checksum mismatch. Remove .ultraprot\uv.exe and retry online.' }"
if errorlevel 1 goto :failed
if exist "%BOOT_PY%" goto :launch
if /i "%UV_OFFLINE%"=="true" goto :offline
if "%UV_OFFLINE%"=="1" goto :offline
echo [Setup] Preparing local Python 3.11.15...
"%UV_EXE%" python install --no-config --no-bin --no-registry 3.11.15
if errorlevel 1 goto :failed
"%UV_EXE%" venv --no-config --no-project --managed-python --no-python-downloads --python 3.11.15 .ultraprot\bootstrap
if errorlevel 1 goto :failed

:launch
"%BOOT_PY%" -u scripts\demo_launch.py %*
set "DEMO_RC=%ERRORLEVEL%"
popd
exit /b %DEMO_RC%

:usage
echo Usage: run_demo.cmd [--device auto^|cpu^|cuda^|cuda:N] [--offline]
echo First launch downloads uv, Python 3.11.15, dependencies and 4 official models.
echo Run again with --offline to require the local installation and weights.
popd
exit /b 0

:download_failed
if exist "%WHEEL%" del /q "%WHEEL%"
if exist "%WHEEL%.exe" del /q "%WHEEL%.exe"
echo [Error] Failed to download or unpack uv. Check connectivity, curl.exe and Windows PowerShell. 1>&2
goto :failed

:offline
echo [Error] Local bootstrap missing. Run once online before using --offline. 1>&2
:failed
popd
exit /b 1
