@echo off
rem ===========================================================================
rem  Phase 0 baseline run:  run_phase0.bat cpu|gpu   (required: no default, it was too easy to miss)
rem   1. trains <repo>\output\datasets\reddit-posts.txt with output\config.json
rem      (gpu adds -train config.train.gpu.json), unattended (-y)
rem   2. moves the run's artifacts to output\model\reddit-posts_<mode>
rem   3. runs the Python parity check on them
rem  Console log: output\logs\phase0_<mode>.log
rem ===========================================================================
setlocal
set "MODE=%~1"
if /I not "%MODE%"=="cpu" if /I not "%MODE%"=="gpu" (
  echo Usage: run_phase0.bat cpu^|gpu
  echo   cpu: output\config.json as is ^(UseGPUTraining false^)
  echo   gpu: adds -train config.train.gpu.json ^(UseGPUTraining true^)
  exit /b 2
)
set "HERE=%~dp0"
for %%I in ("%HERE%..\..") do set "ROOT=%%~fI"
set "NAME=reddit-posts"

cd /d "%ROOT%\output" || exit /b 2
if not exist logs mkdir logs
if exist "model\%NAME%" (
  echo *** output\model\%NAME% exists from an earlier run - move or delete it first.
  exit /b 2
)
if exist "model\%NAME%_%MODE%" (
  echo *** output\model\%NAME%_%MODE% exists - move or delete it first.
  exit /b 2
)

set "TRAINOPT="
if /I "%MODE%"=="gpu" set "TRAINOPT=-train config.train.gpu.json"

echo === Phase 0 (%MODE%) started %DATE% %TIME%
powershell -NoProfile -Command "& .\pascalgpt.trainer.exe -y -c config.json %TRAINOPT% datasets\%NAME%.txt 2>&1 | Tee-Object -FilePath logs\phase0_%MODE%.log; exit $LASTEXITCODE"
set "RC=%ERRORLEVEL%"
echo === trainer exit code %RC%  (%DATE% %TIME%)

if not exist "model\%NAME%" (
  echo *** no model folder produced
  exit /b 1
)
move "model\%NAME%" "model\%NAME%_%MODE%" >nul

python "%ROOT%\Demos\trainer\parity\parity_check.py" "model\%NAME%_%MODE%"
exit /b %ERRORLEVEL%
