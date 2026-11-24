"""
Entrena y EVALUA un Random Forest con dataset_total.csv (el que crea construir_todo.py).

Uso:   python entrenar_random_forest.py dataset_total.csv [--sin-detector] [--binario] [--guardar modelo_rf.joblib] [--importancia]
  --binario: junta DENTRO con FUERA_NO_ZONA_O_NADIE (todo lo que NO debe abrir la puerta) y deja 2 clases: FUERA_ZONA y el resto.
Necesita: pip install pandas scikit-learn joblib

Que hace, y por que:
  - Quita sesion, t_s y las filas DUDOSO (no son rasgos ni etiquetas fiables).
  - La diferencia de fase (en grados) se pasa a seno y coseno: -179 y +179 son el mismo angulo.
  - Evalua dejando UNA SESION entera fuera cada vez (no filas sueltas: a 20 Hz las filas de una sesion son casi iguales
    y el resultado saldria inflado).
  - La importancia de cada rasgo es lenta (muchas predicciones): solo se calcula con --importancia.
  - Con --sin-detector no usa las columnas que salen del detector en directo (score, presencia, distancia), que dependen
    de la configuracion con la que se grabo. Conviene comparar con y sin ellas.
"""
import sys, time
_T0 = time.time()
print("Cargando librerias (la primera vez tras instalar puede tardar 1-3 minutos; las siguientes, segundos)...", flush=True)
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, LeaveOneGroupOut

DETECTOR = ["score_medio", "score_max", "detector_presente", "dist_detector_m", "dist_std_m", "pendiente_m_s"]
NO_RASGOS = ["sesion", "t_s", "etiqueta"]

def preparar_rasgos(df, sin_detector=False):
    """Convierte las columnas del dataset en la tabla X que entiende el modelo. USA ESTA MISMA FUNCION EN TIEMPO REAL."""
    X = df.drop(columns=[c for c in NO_RASGOS if c in df.columns]).copy()
    fase = np.radians(X.pop("dif_fase_RX_grados"))
    X["fase_sin"], X["fase_cos"] = np.sin(fase), np.cos(fase)
    if sin_detector:
        X = X.drop(columns=[c for c in DETECTOR if c in X.columns])
    return X                      # dist_detector_m = -1 (nadie) se deja tal cual: a un arbol le da igual

print("Librerias cargadas en %.0f s." % (time.time() - _T0), flush=True)

def nuevo_modelo():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=1, random_state=0)

def main():
    import time; t_ini = time.time()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ruta = args[0] if args else "dataset_total.csv"
    sin_det = "--sin-detector" in sys.argv
    guardar = sys.argv[sys.argv.index("--guardar") + 1] if "--guardar" in sys.argv else None

    df = pd.read_csv(ruta)
    if "--binario" in sys.argv:
        df["etiqueta"] = df["etiqueta"].replace({"DENTRO": "FUERA_NO_ZONA_O_NADIE"})
        print("MODO BINARIO: DENTRO se junta con FUERA_NO_ZONA_O_NADIE (no abrir).")
    antes = len(df)
    df = df[df["etiqueta"] != "DUDOSO"].reset_index(drop=True)
    print("%d filas (%d descartadas por DUDOSO) de %d sesiones" % (len(df), antes - len(df), df["sesion"].nunique()))
    print("Filas por etiqueta:", df["etiqueta"].value_counts().to_dict())
    X, y, grupos = preparar_rasgos(df, sin_det), df["etiqueta"], df["sesion"]
    print("Rasgos (%d): %s%s\n" % (X.shape[1], ", ".join(X.columns), "  [SIN columnas del detector]" if sin_det else ""))
    if y.nunique() < 2:
        sys.exit("Hace falta al menos 2 etiquetas distintas para entrenar.")

    cv = LeaveOneGroupOut() if grupos.nunique() <= 60 else GroupKFold(n_splits=10)   # una sesion entera fuera cada vez
    pred = pd.Series(index=df.index, dtype=object)
    for entreno, prueba in cv.split(X, y, grupos):
        m = nuevo_modelo().fit(X.iloc[entreno], y.iloc[entreno])
        pred.iloc[prueba] = m.predict(X.iloc[prueba])
    clases = sorted(y.unique())
    print("== Acierto al dejar cada sesion fuera (el modelo NO la ha visto)")
    por_sesion = df.assign(ok=(pred == y)).groupby("sesion")["ok"].mean()
    for s, a in por_sesion.items():
        print("   %-22s %5.1f %%   (clase real: %s)" % (s, 100 * a, y[df["sesion"] == s].iloc[0]))
    print("\nAcierto total: %.1f %%" % (100 * accuracy_score(y, pred)))
    print("\nMatriz de confusion (filas = real, columnas = prediccion):")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=clases), index=clases, columns=clases).to_string())
    print("\n" + classification_report(y, pred, digits=3, zero_division=0))
    if "FUERA_ZONA" in clases:
        no_z = y != "FUERA_ZONA"; z = y == "FUERA_ZONA"
        print("FALSA APERTURA (no era FUERA_ZONA y el modelo dijo FUERA_ZONA): %.1f %%" % (100 * (pred[no_z] == "FUERA_ZONA").mean()))
        print("FALLO DE APERTURA (era FUERA_ZONA y el modelo dijo otra cosa):   %.1f %%" % (100 * (pred[z] != "FUERA_ZONA").mean()))
    if "--importancia" in sys.argv:
        from sklearn.inspection import permutation_importance
        # Importancia: se deja fuera ~30 % de las sesiones (varias a la vez, asi el test tiene las dos clases) y se repite 5 veces.
        imp = np.zeros(X.shape[1]); veces = 0
        for entreno, prueba in GroupShuffleSplit(n_splits=5, test_size=0.3, random_state=0).split(X, y, grupos):
            if y.iloc[prueba].nunique() < 2:
                continue
            m = nuevo_modelo().fit(X.iloc[entreno], y.iloc[entreno])
            imp += permutation_importance(m, X.iloc[prueba], y.iloc[prueba], n_repeats=3, random_state=0, n_jobs=1).importances_mean; veces += 1
        print("\n== Importancia de cada rasgo (cuanto baja el acierto si se desordena), de mayor a menor")
        print("   OJO: con rasgos muy parecidos entre si (pico, energia...) la importancia se reparte y cada uno sale baja.")
        for n, v in sorted(zip(X.columns, imp / max(veces, 1)), key=lambda t: -t[1]):
            print("   %-22s %+.3f" % (n, v))
    else:
        print("\n(La importancia de cada rasgo no se ha calculado; anade --importancia si la quieres, tarda mas.)")
    if guardar:
        import joblib
        modelo = nuevo_modelo().fit(X, y)
        joblib.dump({"modelo": modelo, "rasgos": list(X.columns), "sin_detector": sin_det}, guardar)
        print("\nModelo entrenado con todas las sesiones guardado en", guardar)
    print("\nTiempo total: %.0f s" % (time.time() - t_ini))

if __name__ == "__main__":
    main()
