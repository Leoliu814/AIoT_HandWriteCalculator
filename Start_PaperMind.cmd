@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "PYTHONIOENCODING=utf-8"
set "PM_PY="
if exist ".venv\Scripts\python.exe" set "PM_PY=.venv\Scripts\python.exe"
if not defined PM_PY (
  for /f "delims=" %%P in ('where.exe python.exe 2^>nul ^| findstr.exe /I /V /L "WindowsApps"') do (
    if not defined PM_PY (
      "%%P" -c "import numpy, cv2, PIL" >nul 2>&1
      if not errorlevel 1 set "PM_PY=%%P"
    )
  )
)
if not defined PM_PY goto :setup
echo PaperMind - http://127.0.0.1:8765/
echo Keep this window open while using PaperMind. Ctrl+C stops the server.
"%PM_PY%" -u app.py --open
if errorlevel 1 goto :setup
popd
endlocal
exit /b 0

:setup
echo Could not start PaperMind. Check the error above and see README.md.
echo To set up a local environment, run these commands in the project folder:
echo   py -3.12 -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
popd
pause
endlocal
exit /b 1
