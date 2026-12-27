@echo off
setlocal
pushd "%~dp0.."
set "PYTHONPATH=%CD%\src"
python -X utf8 -B -m ldm.mentor.trial --manifest "%LOCALAPPDATA%\LocalDecisionModels\mentor-projected-lab.json" --run-projected-synthetic
set "rc=%ERRORLEVEL%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
