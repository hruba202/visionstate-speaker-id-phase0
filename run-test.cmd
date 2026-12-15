@echo off
setlocal
if defined VISIONSTATE_PYTHON goto selected
py -3 -c "import sys; sys.exit(sys.version_info < (3,11))" >nul 2>nul
if errorlevel 1 goto python
py -3 -B "%~dp0tools\run_test.py" %*
exit /b %errorlevel%
:selected
"%VISIONSTATE_PYTHON%" -B "%~dp0tools\run_test.py" %*
exit /b %errorlevel%
:python
python -B "%~dp0tools\run_test.py" %*
exit /b %errorlevel%
