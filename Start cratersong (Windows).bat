@echo off
cd /d "%~dp0"
python -m pip install --quiet . || (echo Install Python from python.org first, ticking "Add to PATH". & pause & exit /b)
python -m cratersong app
pause
