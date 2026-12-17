@echo off
setlocal
rem Build the Win64 Dolphin runner and its PTX in output\.
set "BDSBIN=C:\Program Files (x86)\Embarcadero\Studio\37.0\bin"
call "%BDSBIN%\rsvars.bat"
if not defined MSVC_PATH set "MSVC_PATH=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx86\x64"
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not defined OUTDIR set "OUTDIR=%ROOT%\output"
set "DCUDIR=%OUTDIR%\dcu_runner"
if not exist "%DCUDIR%" mkdir "%DCUDIR%"
if not exist "%DCUDIR%" exit /b 1

nvcc.exe -ccbin "%MSVC_PATH%" -arch=compute_75 -ptx "%ROOT%\Lib\Cuda\PascalGPT_Inference.cu" -o "%OUTDIR%\PascalGPT_Inference.ptx"
if errorlevel 1 exit /b 1
"%BDSBIN%\dcc64.exe" -B -Q -CC -$R+ -$Q+ -NS"System;Winapi" -U"%ROOT%\Lib;%~dp0." -E"%DCUDIR%" -NU"%DCUDIR%" "%~dp0pascalgpt.runner.dpr"
if errorlevel 1 exit /b 1
copy /Y "%DCUDIR%\pascalgpt.runner.exe" "%OUTDIR%\runner.exe" >nul
if errorlevel 1 exit /b 1
echo Build OK: %OUTDIR%\runner.exe
