@echo off
cd /d "%~dp0"

:: Default configuration (override by setting these env vars before running)
if not defined PAGEINDEX_STORAGE_PATH set PAGEINDEX_STORAGE_PATH=%~dp0.pageindex
if not defined PAGEINDEX_INDEX_MODEL set PAGEINDEX_INDEX_MODEL=gpt-6-luna
if not defined PAGEINDEX_CHAT_MODEL set PAGEINDEX_CHAT_MODEL=gpt-6-sol
if not defined PAGEINDEX_HOST set PAGEINDEX_HOST=0.0.0.0
if not defined PAGEINDEX_PORT set PAGEINDEX_PORT=8083
if not defined PAGEINDEX_STREAM_PATH set PAGEINDEX_STREAM_PATH=/mcp

echo Starting PageIndex MCP server ...
echo   storage : %PAGEINDEX_STORAGE_PATH%
echo   endpoint: http://%PAGEINDEX_HOST%%PAGEINDEX_PORT%%PAGEINDEX_STREAM_PATH%
echo Press CTRL+C to stop.
echo.

"%~dp0.venv\Scripts\python.exe" "%~dp0mcp_server.py"
