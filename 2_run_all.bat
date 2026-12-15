@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
if not exist results mkdir results
echo Full run started. It takes hours. Keep the laptop plugged in. Do not close this window.
echo Start: %date% %time% > results\run_all.txt
echo === 01_download === >> results\run_all.txt
echo Running 01_download ...
python 01_download.py >> results\run_all.txt 2>&1
if errorlevel 1 goto fail
echo 01_download done >> results\run_all.txt
echo === 02_build === >> results\run_all.txt
echo Running 02_build ...
python 02_build.py >> results\run_all.txt 2>&1
if errorlevel 1 goto fail
echo 02_build done >> results\run_all.txt
echo === 03_kld === >> results\run_all.txt
echo Running 03_kld ...
python 03_kld.py >> results\run_all.txt 2>&1
if errorlevel 1 goto fail
echo 03_kld done >> results\run_all.txt
echo === 06_tokens === >> results\run_all.txt
echo Running 06_tokens ...
python 06_tokens.py >> results\run_all.txt 2>&1
if errorlevel 1 goto fail
echo 06_tokens done >> results\run_all.txt
echo === 05_kazmmlu === >> results\run_all.txt
echo Running 05_kazmmlu ...
python 05_kazmmlu.py >> results\run_all.txt 2>&1
if errorlevel 1 goto fail
echo 05_kazmmlu done >> results\run_all.txt
echo ALL DONE >> results\run_all.txt
echo ALL DONE
pause
exit /b 0
:fail
echo FAILED. See the log in results\logs.
echo FAILED >> results\run_all.txt
pause
