@echo off
title Prediksi Permintaan Telur Peternakan A
cd /d "%~dp0"

where py >nul 2>&1
if %errorlevel%==0 (
    set PYTHON_CMD=py
) else (
    set PYTHON_CMD=python
)

echo.
echo ================================================
echo  INSTALASI LIBRARY
echo ================================================
%PYTHON_CMD% -m pip install -r requirements.txt
if errorlevel 1 goto error

echo.
echo ================================================
echo  TRAINING MODEL
echo ================================================
%PYTHON_CMD% train_model.py
if errorlevel 1 goto error

echo.
echo ================================================
echo  MENJALANKAN APLIKASI WEB
echo ================================================
%PYTHON_CMD% -m streamlit run app.py
goto end

:error
echo.
echo Terjadi kesalahan. Pastikan Python sudah terpasang dan koneksi internet aktif saat instalasi library.
pause

:end
