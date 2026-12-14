@echo off
start "" "%~dp0.venv\Scripts\pythonw.exe" -X utf8 -W ignore "%~dp0src\app.py" %*
