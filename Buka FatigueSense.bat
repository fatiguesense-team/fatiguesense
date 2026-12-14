@echo off
title FatigueSense
REM ==================================================================
REM  Klik dua kali file ini untuk membuka aplikasi FatigueSense.
REM  Taruh file ini DI DALAM folder fatiguesense_app (sejajar app.py).
REM ==================================================================

REM Pindah ke folder tempat file .bat ini berada
cd /d "%~dp0"

if not exist "app.py" (
    echo [!] File app.py tidak ditemukan di folder ini:
    echo     %~dp0
    echo     Pindahkan file .bat ini ke dalam folder fatiguesense_app.
    pause
    exit /b 1
)

REM Cari lokasi instalasi Anaconda / Miniconda
set "CONDA_ROOT="
for %%P in ("%USERPROFILE%\anaconda3" "%USERPROFILE%\Anaconda3" "%USERPROFILE%\miniconda3" "%LOCALAPPDATA%\anaconda3" "%LOCALAPPDATA%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\Anaconda3" "C:\ProgramData\miniconda3") do (
    if not defined CONDA_ROOT if exist "%%~P\Scripts\activate.bat" set "CONDA_ROOT=%%~P"
)

if not defined CONDA_ROOT (
    echo [!] Anaconda tidak ditemukan di lokasi biasa.
    echo     Buka Anaconda Prompt, ketik:  where conda
    echo     lalu kirim hasilnya agar file ini bisa disesuaikan.
    pause
    exit /b 1
)

if not exist "%CONDA_ROOT%\envs\fatiguesense\python.exe" (
    echo [!] Environment "fatiguesense" belum ada.
    echo     Buka Anaconda Prompt dan jalankan satu per satu:
    echo       conda create -n fatiguesense python=3.12 -y
    echo       conda activate fatiguesense
    echo       cd /d "%~dp0"
    echo       pip install -r requirements.txt
    pause
    exit /b 1
)

call "%CONDA_ROOT%\Scripts\activate.bat" fatiguesense

echo.
echo ============================================================
echo   FatigueSense sedang dibuka di browser...
echo   JANGAN tutup jendela ini selama aplikasi dipakai.
echo   Untuk menutup aplikasi: tekan Ctrl + C, lalu tutup jendela.
echo ============================================================
echo.

streamlit run app.py

pause
