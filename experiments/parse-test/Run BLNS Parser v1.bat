@echo off
REM BLNS LexisNexis parser v1 - double-click to choose files, or drag an Excel file onto this icon.
"C:\Program Files\Python311\python.exe" "%~dp0BLNS LexisNexis Parser v1.py" %*
if errorlevel 1 pause
