@echo off
rem Startet die GUI der Gleisquerschnitt-Auswertung (Python 3.10+ und requirements.txt vorausgesetzt)
cd /d "%~dp0"
python gui.py %*
if errorlevel 1 pause
