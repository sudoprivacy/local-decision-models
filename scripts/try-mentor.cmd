@echo off
setlocal
pushd "%~dp0.."
set "PYTHONPATH=%CD%\src"
python -X utf8 -B -m ldm.mentor.preview
set "rc=%ERRORLEVEL%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
