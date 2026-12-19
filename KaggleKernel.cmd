@echo off
setlocal
set "PYTHONPATH=%~dp0.kaggle-deps;%PYTHONPATH%"
set "KCLI=%LOCALAPPDATA%\Programs\Python\Python312\Scripts\kaggle.exe"
if not exist "%KCLI%" set "KCLI=kaggle"
if /i "%~1"=="check" goto check
if /i "%~1"=="status" goto status
if /i "%~1"=="push" goto push
echo Usage: KaggleKernel.cmd check ^| push ^| status
exit /b 2
:check
"%KCLI%" --version
exit /b %errorlevel%
:push
"%KCLI%" kernels push -p "%~dp0kaggle\14_horizons"
if errorlevel 1 exit /b 1
:status
"%KCLI%" kernels status parthasati/small-model-matched-spans
exit /b %errorlevel%
