@echo off
REM BLNS Match Test Formatter - double-click, pick the test data file, then where to save.
"C:\Program Files\Python311\python.exe" "%~dp0BLNS Match Test Formatter.py" %*
if errorlevel 1 pause
