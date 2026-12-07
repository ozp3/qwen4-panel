@echo off
rem Double-click: opens the Qwen4 panel (llama.cpp chat + load settings). Nothing is loaded at start.
rem If the panel is already running, this only opens it in the browser.
rem Closing this window (or Ctrl-C in it) unloads the model and stops the server.
title Qwen4 Panel
cd /d "%~dp0"
where pwsh >nul 2>nul
if %errorlevel%==0 (set "PSH=pwsh") else (set "PSH=powershell")
%PSH% -NoProfile -ExecutionPolicy Bypass -File "%~dp0Start-Qwen4Panel.ps1" %*
if errorlevel 1 pause
