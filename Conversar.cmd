@echo off
setlocal
pushd "%~dp0" || exit /b 1
if not exist ".venv\Scripts\python.exe" (
    echo Para preparar o ambiente Python, siga "Reproduzir em Python" no README.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" "src\conversar.py"
if errorlevel 1 pause
popd
