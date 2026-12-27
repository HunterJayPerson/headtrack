@echo off
if not exist "%~dp0install.ps1" (
  echo Extract the whole zip first: right-click it, then Extract All. Then run Install.cmd from the new folder.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
set result=%errorlevel%
if not defined CI pause
exit /b %result%
