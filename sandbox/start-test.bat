@echo off
cd /d "%~dp0"
set PYTHONUTF8=1
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))" || (echo Python 3.10 or newer is needed: https://www.python.org/downloads/ & pause & exit /b 1)
if not exist venv\Scripts\python.exe %PY% -m venv venv || (pause & exit /b 1)
venv\Scripts\python.exe -m pip install -q -r ..\requirements.txt || (pause & exit /b 1)
venv\Scripts\python.exe sandbox_test.py
pause
