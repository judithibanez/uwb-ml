@echo off
cd /d "%~dp0"
echo Instalando lo necesario...
py -m pip install numpy pandas openpyxl scikit-learn joblib
echo.
echo Entrenando en modo ABRIR / NO ABRIR: FUERA_ZONA contra todo lo demas (DENTRO + lejos + nadie).
py ml\entrenar_random_forest.py grabaciones\dataset_total.csv --sin-detector --binario
echo.
pause
