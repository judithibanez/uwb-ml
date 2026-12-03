@echo off
cd /d "%~dp0"
echo Instalando lo necesario...
py -m pip install numpy pandas openpyxl scikit-learn joblib
echo.
echo Entrenando el Random Forest con 3 clases (DENTRO, FUERA_ZONA, FUERA_NO_ZONA_O_NADIE). Tarda ~1 minuto.
echo (necesita haber hecho antes 1_construir_dataset.bat)
py ml\entrenar_random_forest.py grabaciones\dataset_total.csv --sin-detector --guardar modelo_rf.joblib
echo.
pause
