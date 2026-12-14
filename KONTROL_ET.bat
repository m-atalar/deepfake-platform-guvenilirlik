@echo off
chcp 65001 >nul
if "%~1"=="" (
  echo Bir gorseli bu dosyanin ustune surukleyip birak.
) else (
  "%~dp0.venv\Scripts\python.exe" -X utf8 -W ignore "%~dp0src\analyze.py" %*
)
echo.
pause
