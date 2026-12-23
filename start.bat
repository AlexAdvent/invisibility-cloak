@echo off
cd /d "%~dp0"
uv run invisibility-cloak %*
if errorlevel 1 pause
