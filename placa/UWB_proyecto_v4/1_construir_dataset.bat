@echo off
cd /d "%~dp0"
echo Instalando lo necesario (solo la primera vez tarda)...
py -m pip install numpy pandas openpyxl
echo.
echo Construyendo el dataset de todas las sesiones...
py ml\construir_todo.py documentos\plantilla_sesiones_completa.xlsx grabaciones --excel
echo.
echo Listo. El resultado esta en la carpeta grabaciones: dataset_total.xlsx y dataset_total.csv
echo Mira los AVISO de arriba: dicen que sesiones no han entrado y por que.
pause
