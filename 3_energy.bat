@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist results mkdir results
echo Energy measurement. Plug in the laptop, close everything else, do not touch it until ALL DONE.
echo Start: %date% %time% > results\energy.txt
echo === 04_speed_energy === >> results\energy.txt
echo Running 04_speed_energy ...
python 04_speed_energy.py >> results\energy.txt 2>&1
if errorlevel 1 goto fail
echo 04_speed_energy done >> results\energy.txt
echo ALL DONE >> results\energy.txt
echo ALL DONE
pause
exit /b 0
:fail
echo FAILED. See the log in results\logs.
echo FAILED >> results\energy.txt
pause
