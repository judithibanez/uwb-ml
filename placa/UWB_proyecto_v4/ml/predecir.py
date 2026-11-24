"""
Usa el modelo entrenado (modelo_rf.joblib) sobre UNA grabacion y dice, ventana a ventana, que clase predice.

Uso:   python predecir.py CARPETA_DE_LA_SESION [modelo_rf.joblib]
La carpeta debe tener cir_clean_all.npy y presence_track.csv (las crea main.py).
Crea CARPETA_DE_LA_SESION/predicciones.csv con: t_s, prediccion, y la probabilidad de cada clase.
Calcula los rasgos con las MISMAS funciones que construir_dataset.py, asi que coinciden con los del entrenamiento.
"""
import os, sys
import numpy as np
import pandas as pd
import joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import construir_dataset as cd
from entrenar_random_forest import preparar_rasgos

def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    carpeta = sys.argv[1]
    ruta_modelo = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelo_rf.joblib")
    if not os.path.exists(ruta_modelo):
        sys.exit("No encuentro el modelo en %s. Pasa su ruta como segundo argumento." % os.path.abspath(ruta_modelo))
    d = joblib.load(ruta_modelo); modelo = d["modelo"]
    cir, tf, det = cd.cargar_sesion(carpeta)
    filas, t = [], cd.T_INICIO_S
    while t <= det["t"][-1]:
        r = cd.rasgos_ventana(cir, tf, det, t)
        if r:
            r["t_s"] = round(t, 1); filas.append(r)
        t += cd.PASO_S
    if not filas:
        sys.exit("No se han podido calcular rasgos (la sesion es muy corta o no tiene datos).")
    df = pd.DataFrame(filas)
    X = preparar_rasgos(df, d["sin_detector"])[d["rasgos"]]
    prob = modelo.predict_proba(X)
    out = pd.DataFrame({"t_s": df["t_s"], "prediccion": modelo.classes_[prob.argmax(axis=1)]})
    for i, c in enumerate(modelo.classes_):
        out["prob_" + c] = prob[:, i].round(3)
    salida = os.path.join(carpeta, "predicciones.csv")
    out.to_csv(salida, index=False)
    print("%d ventanas -> %s" % (len(out), salida))
    print("\nReparto de predicciones en toda la sesion:")
    for c, n in out["prediccion"].value_counts().items():
        print("   %-24s %5.1f %%" % (c, 100 * n / len(out)))
    print("\nPor tramos de 10 s (clase mas frecuente y porcentaje):")
    for a in range(0, int(out["t_s"].max()) + 1, 10):
        b = out[(out["t_s"] >= a) & (out["t_s"] < a + 10)]
        if len(b):
            vc = b["prediccion"].value_counts()
            print("   %3d-%3d s   %-24s %3.0f %%" % (a, a + 10, vc.index[0], 100 * vc.iloc[0] / len(b)))
    print("\nOJO: este modelo solo distingue ZONA de NO ZONA por distancia. Todavia no sabe si alguien esta DENTRO o FUERA de la puerta.")

if __name__ == "__main__":
    main()
