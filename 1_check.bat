@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist results mkdir results
echo Installing packages...
python -m pip install huggingface_hub pandas matplotlib
python 00_check_env.py > results\check.txt 2>&1
type results\check.txt
echo.
echo DONE. You can close this window.
pause
