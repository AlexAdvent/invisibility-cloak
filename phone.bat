@echo off
rem Invisibility cloak with the phone as the camera (IP Webcam app, phone upright).
rem PHONE: the address IP Webcam shows. It can change when the phone's hotspot restarts.
rem The room picture and cloth colour you accept with K are saved in saved\phone and
rem used again next time. Press C to measure the colour again, B to record the room again.
cd /d "%~dp0"
set PHONE=http://10.61.136.173:8080/video
uv run invisibility-cloak --camera %PHONE% --rotate 90 %*
if errorlevel 1 pause
