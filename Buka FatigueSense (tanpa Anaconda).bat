@echo off
title FatigueSense
REM ==================================================================
REM  Untuk komputer TANPA Anaconda. Cukup Python dari python.org.
REM  Klik dua kali file ini. Pertama kali: install library (beberapa
REM  menit, butuh internet). Berikutnya langsung terbuka.
REM  Taruh file ini DI DALAM folder fatiguesense_app (sejajar app.py).
REM ==================================================================

cd /d "%~dp0"

if not exist "app.py" (
    echo [!] File app.py tidak ditemukan di folder ini:
    echo     %~dp0
    echo     Pindahkan file .bat ini ke dalam folder fatiguesense_app.
    pause
    exit /b 1
)

REM ---- Cari Python ----
set "PY="
where py >nul 2>nul
if not errorlevel 1 (
    set "PY=py -3"
    goto :found
)
where python >nul 2>nul
if not errorlevel 1 (
    set "PY=python"
    goto :found
)
echo [!] Python belum terpasang.
echo     1. Buka https://www.python.org/downloads/ lalu download Python 3.12
echo     2. Saat install, CENTANG "Add python.exe to PATH"
echo     3. Setelah selesai, klik dua kali file ini lagi.
pause
exit /b 1

:found
REM ---- Buat lingkungan Python khusus aplikasi ini (sekali saja) ----
if exist ".venv\installed.ok" goto :run

echo.
echo === Persiapan pertama kali: membuat lingkungan Python ...
if not exist ".venv\Scripts\python.exe" (
    %PY% -m venv .venv
    if errorlevel 1 (
        echo [!] Gagal membuat lingkungan Python. Pastikan Python 3.10 atau lebih baru.
        pause
        exit /b 1
    )
)

echo === Menginstall library (butuh internet, bisa beberapa menit) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo.
    echo [i] Install lengkap gagal, mencoba lagi tanpa xgboost ^(opsional^) ...
    findstr /v /i "xgboost" requirements.txt > "%TEMP%\fs_req.txt"
    ".venv\Scripts\python.exe" -m pip install -r "%TEMP%\fs_req.txt"
    if errorlevel 1 (
        echo [!] Install library gagal. Cek koneksi internet lalu coba lagi.
        pause
        exit /b 1
    )
)
echo ok> ".venv\installed.ok"

:run
echo.
echo === FatigueSense berjalan di http://localhost:8501
echo     Jangan tutup jendela ini selama aplikasi dipakai.
echo     Untuk berhenti: tutup jendela ini atau tekan Ctrl+C.
echo.
REM buka browser beberapa detik setelah server menyala
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.port 8501
pause
