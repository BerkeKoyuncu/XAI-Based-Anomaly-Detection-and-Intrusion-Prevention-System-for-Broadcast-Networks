@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv || goto fail
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu || goto fail
"%PY%" -m pip install -r requirements.txt || goto fail
"%PY%" -m unittest discover -v || goto fail
set "OUT=runs\try-%RANDOM%-%RANDOM%"
"%PY%" main.py --runs "%OUT%" demo || goto fail
"%PY%" main.py --runs "%OUT%" predict demo-baseline examples\window.json || goto fail
echo.
echo Synthetic demo completed. Reports in %OUT%
pause
exit /b 0
:fail
echo Please check Python 3.12, your connection and the error above.
pause
exit /b 1
