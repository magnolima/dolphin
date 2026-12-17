@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "BIN=%~dp0..\..\..\output\pyenv\llama-b13385"
cl.exe /nologo /O2 /EHsc /std:c++17 /I"%BIN%\include" "%~dp0llama_logits.cpp" /Fo"%BIN%\llama_logits.obj" /Fe"%BIN%\llama_logits.exe"
