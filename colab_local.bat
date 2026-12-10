@echo off
REM Portable local launcher for DAS-TensegrityOS Colab Hybrid CLI & Official colab-cli
setlocal
if "%1"=="raw" (
    shift
    if exist "%USERPROFILE%\.local\bin\colab.exe" (
        "%USERPROFILE%\.local\bin\colab.exe" %1 %2 %3 %4 %5 %6 %7 %8 %9
    ) else (
        colab %1 %2 %3 %4 %5 %6 %7 %8 %9
    )
) else (
    python "%~dp0python\colab_hybrid_client.py" %*
)
