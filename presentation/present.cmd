@echo off
rem Serves the deck locally (the speaker view needs http, not file://) and opens it.
cd /d "%~dp0"
start "" http://127.0.0.1:8766/index.html
python -m http.server 8766 --bind 127.0.0.1
