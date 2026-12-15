@echo off
rem GUI launcher. llama-server is started by the app when needed
rem and stop with the stop button or the window; ones already running are
rem left alone.
setlocal
set "ROOT=%~dp0"
start "" "%ROOT%.venv\Scripts\pythonw.exe" "%ROOT%gui.py"
endlocal
