@echo off
setlocal
cd /d "%~dp0"
set "PATH=%CD%\runs\tools\platform-tools;%PATH%"
".venv\Scripts\python.exe" %*
