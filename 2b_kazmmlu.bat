@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist results mkdir results
echo KazMMLU accuracy run. Keep the laptop plugged in. Do not close this window.
echo Start: %date% %time% > results\kazmmlu_log.txt
python 05_kazmmlu.py >> results\kazmmlu_log.txt 2>&1
if errorlevel 1 goto fail
echo ALL DONE >> results\kazmmlu_log.txt
echo ALL DONE
pause
exit /b 0
:fail
echo FAILED. See the log in results\logs.
echo FAILED >> results\kazmmlu_log.txt
pause
