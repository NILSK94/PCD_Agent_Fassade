@echo off
rem Batch reconstruction with the Codex agent (Start.bat must be running).
rem   Batch.bat "<dataset folder>" [options]   e.g. Batch.bat datasets_incoming\facade_example
rem   Batch.bat                                 every folder in datasets_incoming that has a batch.yaml
rem   Options: --retry-failed, --rerun <scan>, --check, --prepare-only
setlocal
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" -m scanbim.batch %*
set "SCANBIM_BATCH_EXIT=%ERRORLEVEL%"
pause
exit /b %SCANBIM_BATCH_EXIT%
