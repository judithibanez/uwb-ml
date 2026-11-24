"""
Crea un zip LIGERO con solo lo necesario de cada sesion, para mandarlo o guardarlo.

Uso:   python preparar_zip.py CARPETA_GRABACIONES [PLANTILLA.xlsx]
Incluye de cada carpeta: cir_clean_all.npy (en precision reducida, la mitad de tamano), presence_track.csv y presence.csv.
Deja fuera los .bin y los CSV enormes. Crea CARPETA_GRABACIONES/grabaciones_ligero.zip
"""
import glob, io, os, sys, zipfile
import numpy as np

raiz = sys.argv[1] if len(sys.argv) > 1 else "."
extra = sys.argv[2:]
carpetas = sorted(os.path.dirname(p) for p in glob.glob(os.path.join(raiz, "*", "cir_clean_all.npy")))
if not carpetas:
    sys.exit("No encuentro ninguna sesion (carpetas con cir_clean_all.npy) dentro de %s" % raiz)
salida = os.path.join(raiz, "grabaciones_ligero.zip")
with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
    for c in carpetas:
        nombre = os.path.basename(c)
        buf = io.BytesIO(); np.save(buf, np.load(os.path.join(c, "cir_clean_all.npy")).astype(np.complex64))
        z.writestr(nombre + "/cir_clean_all.npy", buf.getvalue())
        for f in ("presence_track.csv", "presence.csv"):
            if os.path.exists(os.path.join(c, f)):
                z.write(os.path.join(c, f), nombre + "/" + f)
    for e in extra:
        z.write(e, os.path.basename(e))
print("%d sesiones -> %s (%.1f MB)" % (len(carpetas), salida, os.path.getsize(salida) / 1e6))
