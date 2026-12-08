@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if not exist ".venv-cuda\Scripts\python.exe" (
    py -3.10 -m venv .venv-cuda
    if errorlevel 1 goto failed
)
".venv-cuda\Scripts\python.exe" -m pip --disable-pip-version-check install -r requirements-cuda.txt
if errorlevel 1 goto failed
".venv-cuda\Scripts\python.exe" server.py %*
if not errorlevel 1 exit /b 0
:failed
echo Check the error above. Windows 64-bit Python 3.10 is required.
pause
exit /b 1
