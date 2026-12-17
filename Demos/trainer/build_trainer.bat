@echo off
rem ===========================================================================
rem  Build the Dolphin trainer demo (Win64) with the command-line compiler.
rem  Output: <repo>\output\pascalgpt.trainer.exe   DCUs: <repo>\output\dcu  (set OUTDIR to build elsewhere)
rem  Usage:  build_trainer.bat [debug]
rem ===========================================================================
setlocal

set "BDSBIN=C:\Program Files (x86)\Embarcadero\Studio\37.0\bin"
call "%BDSBIN%\rsvars.bat"

set "HERE=%~dp0"
for %%I in ("%HERE%..\..") do set "ROOT=%%~fI"
if "%MRMATH_DIR%"=="" set "MRMATH_DIR=%ROOT%\ThirdParty\MrMath"

rem Dolphin needs MrMath's Matrix.pas with the Dolphin patch (Mult/MultT1/MultT2 overloads that
rem write into an existing Result matrix), see ThirdParty\MrMath\MRMATH_PATCH.md. Fail early if it is missing.
if not exist "%MRMATH_DIR%\Matrix.pas" (
  echo *** MrMath not found: %MRMATH_DIR%\Matrix.pas  ^(set MRMATH_DIR^)
  exit /b 2
)
findstr /C:"procedure MultT1(Value : TDoubleMatrix; Result : TDoubleMatrix)" "%MRMATH_DIR%\Matrix.pas" >nul
if errorlevel 1 (
  echo *** %MRMATH_DIR%\Matrix.pas lacks the Dolphin patch, see ThirdParty\MrMath\MRMATH_PATCH.md
  exit /b 2
)

rem OUTDIR can be preset (e.g. a scratch folder, to build while a run uses output\pascalgpt.trainer.exe)
if "%OUTDIR%"=="" set "OUTDIR=%ROOT%\output"
set "DCUDIR=%OUTDIR%\dcu"
if not exist "%DCUDIR%" mkdir "%DCUDIR%"

set "UNITS=%ROOT%\Lib;%MRMATH_DIR%"
set "NS=System;Xml;Data;Datasnap;Web;Soap;Winapi;System.Win;Data.Win;Datasnap.Win;Web.Win;Soap.Win;Xml.Win"

set "DEFS=RELEASE"
set "OPTS=-$O+"
if /I "%1"=="debug" (
  set "DEFS=DEBUG"
  set "OPTS=-$O- -$D+ -$L+ -V"
)

pushd "%HERE%"
rem -CC = console target (the .dproj sets DCC_ConsoleTarget; without it errors go to a message box)
"%BDSBIN%\dcc64.exe" -B -Q -CC %OPTS% -D%DEFS% -NS"%NS%" -U"%UNITS%" -I"%UNITS%" -R"%UNITS%" -E"%OUTDIR%" -NU"%DCUDIR%" pascalgpt.trainer.dpr
set "RC=%ERRORLEVEL%"
popd

if not "%RC%"=="0" (
  echo *** BUILD FAILED ^(%RC%^)
  exit /b %RC%
)
rem Phase 3: the trainer copies these into every exported model folder (config.json auto_map)
if not exist "%OUTDIR%\hf" mkdir "%OUTDIR%\hf"
copy /Y "%ROOT%\Python\hf\configuration_pascalgpt.py" "%OUTDIR%\hf\" >nul
copy /Y "%ROOT%\Python\hf\modeling_pascalgpt.py" "%OUTDIR%\hf\" >nul
echo Build OK: %OUTDIR%\pascalgpt.trainer.exe
exit /b 0
