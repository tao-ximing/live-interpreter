@echo off
rem CLI launcher. llama-server is started by the app when needed
rem and stop when it exits; ones already running are left alone.
setlocal
set "ROOT=%~dp0"
"%ROOT%.venv\Scripts\python.exe" "%ROOT%app.py" %*
endlocal
