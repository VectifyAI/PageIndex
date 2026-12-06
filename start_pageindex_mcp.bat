@echo off
cd /d "%~dp0"

:: Default configuration (override by setting these env vars before running)
if not defined PAGEINDEX_STORAGE_PATH set PAGEINDEX_STORAGE_PATH=%~dp0.pageindex
if not defined PAGEINDEX_LLM_MODEL set PAGEINDEX_LLM_MODEL=35B-A3B
if not defined PAGEINDEX_HOST set PAGEINDEX_HOST=127.0.0.1
if not defined PAGEINDEX_PORT set PAGEINDEX_PORT=8083
if not defined PAGEINDEX_STREAM_PATH set PAGEINDEX_STREAM_PATH=/mcp

echo Starting PageIndex MCP server ...
echo   storage : %PAGEINDEX_STORAGE_PATH%
echo   endpoint: http://%PAGEINDEX_HOST%:%PAGEINDEX_PORT%%PAGEINDEX_STREAM_PATH%
if defined PAGEINDEX_MCP_TOKEN (
  echo   auth    : Bearer token required ^(PAGEINDEX_MCP_TOKEN is set^)
) else (
  echo   auth    : loopback only — set PAGEINDEX_MCP_TOKEN before binding a non-loopback host
)
echo Press CTRL+C to stop.
echo.

"%~dp0.venv\Scripts\python.exe" "%~dp0mcp_server.py"
