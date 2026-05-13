@echo off

:: -----------------------------------------------------------
:: 1. CONFIGURATION (DEFINE THE COMPILER PATH HERE)
:: -----------------------------------------------------------
set "MSVC_PATH=c:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx86\x64"

:: -----------------------------------------------------------
:: 2. PARAMETER VERIFICATION
:: -----------------------------------------------------------
if "%~1" == "" goto :SYNTAX

:: -----------------------------------------------------------
:: 3. FILE CONFIGURATION
:: -----------------------------------------------------------
set "InputFile=%~1"
set "OutputFile=%InputFile:.cu=.ptx%"
set "OutputFile=%OutputFile:.cuh=.ptx%"

:: -----------------------------------------------------------
:: 4. EXECUTING THE NVCC COMMAND
:: -----------------------------------------------------------
echo Compiling %InputFile% to %OutputFile% (PTX)...
echo Using MSVC Path: %MSVC_PATH%

nvcc -ccbin "%MSVC_PATH%" "%InputFile%" -ptx -o "%OutputFile%"

goto :EOF

:: -----------------------------------------------------------
:: SYNTAX LABEL / HELP
:: -----------------------------------------------------------
:SYNTAX
echo.

echo ERROR: Input file name not specified.

echo.
echo Syntax: %~n0 ^<input_file.cu^>
echo.

echo Example: %~n0 test.cu
echo.

goto :EOF

:: End of script
:EOF