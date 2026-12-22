@echo off
REM Usage: build.bat [msvc|clang-windows|mingw] [Debug|Release]
setlocal
set "PRESET=%~1"
set "CONFIG=%~2"
if "%PRESET%"=="" set "PRESET=mingw"
if "%CONFIG%"=="" set "CONFIG=Debug"

pushd "%~dp0"
cmake --preset %PRESET% && cmake --build build/%PRESET% --config %CONFIG% --parallel
set "RESULT=%ERRORLEVEL%"
popd
exit /b %RESULT%
