@echo off
rem Evaluation: without arguments the Evaluation Monitor (Start.bat starts it automatically).
rem   Evaluation.bat update     bring data\results up to date (IFC, meshes, RQ1 table)
rem   Evaluation.bat export | rmse [--all] | c2m [--write-crops] | view [--open] | help
setlocal
pushd "%~dp0"
".venv\Scripts\python.exe" -m scanbim.evaluation %*
set "EVAL_EXIT=%errorlevel%"
popd
if not "%EVAL_EXIT%"=="0" pause
exit /b %EVAL_EXIT%
