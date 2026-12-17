@echo off
cd /d "%~dp0"

:: Default configuration (override by setting these env vars before running)
:: Set PAGEINDEX_LLM_KEY and PAGEINDEX_MCP_TOKEN in the environment.
:: Do not put those secrets in this file.
if not defined PAGEINDEX_STORAGE_PATH set PAGEINDEX_STORAGE_PATH=%~dp0.pageindex
if not defined PAGEINDEX_LLM_MODEL set PAGEINDEX_LLM_MODEL=Qwen4-35B-A3B
if not defined PAGEINDEX_HOST set PAGEINDEX_HOST=127.0.0.1
if not defined PAGEINDEX_PORT set PAGEINDEX_PORT=8083
if not defined PAGEINDEX_STREAM_PATH set PAGEINDEX_STREAM_PATH=/mcp
if not defined PAGEINDEX_INBOX set PAGEINDEX_INBOX=%~dp0inbox

echo Starting PageIndex MCP server ...
echo   storage : %PAGEINDEX_STORAGE_PATH%
echo   endpoint: http://%PAGEINDEX_HOST%:%PAGEINDEX_PORT%%PAGEINDEX_STREAM_PATH%
if defined PAGEINDEX_MCP_TOKEN (
  echo   auth    : loopback open; other clients need the Bearer token
) else (
  echo   auth    : loopback only - set PAGEINDEX_MCP_TOKEN before binding a non-loopback host
)
echo Press CTRL+C to stop.
echo.

"%~dp0.venv\Scripts\python.exe" "%~dp0mcp_server.py"
