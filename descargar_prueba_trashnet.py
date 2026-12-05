"""Prueba de funcionamiento con imágenes públicas (TrashNet).

SOLO para comprobar que todo el flujo funciona antes de tomar tus fotos.
Úsalo en una COPIA del proyecto, nunca en la carpeta que vas a entregar:
el reto exige fotos propias.

Descarga TrashNet (~43 MB, Gary Thung y Mindy Yang, Stanford) y copia
20 imágenes por clase (15 de entrenamiento y 5 de prueba) en fotos_originales/.

Uso:  python descargar_prueba_trashnet.py
"""
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

from config import EXTENSIONES, FOTOS_ORIGINALES, RAIZ

URL = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
ZIP = RAIZ / "trashnet.zip"
EQUIVALENCIAS = {"metal": "metal", "paper": "papel", "plastic": "plastico"}
ENTRENAMIENTO, PRUEBA = 15, 5


def ya_hay_fotos():
    return any(p.suffix.lower() in EXTENSIONES for p in FOTOS_ORIGINALES.rglob("*"))


def progreso(bloques, tamano_bloque, total):
    hecho = min(bloques * tamano_bloque, total)
    print(f"\r  Descargando: {hecho / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)


def main():
    if "prueba" not in RAIZ.name.lower():
        respuesta = input(f"Estás en '{RAIZ.name}'. Este script es para una COPIA de prueba.\n"
                          "¿Continuar de todas formas? (s/n): ")
        if respuesta.strip().lower() != "s":
            sys.exit("Cancelado.")
    if ya_hay_fotos():
        sys.exit("fotos_originales/ ya tiene imágenes. No se mezclan con TrashNet. Cancelado.")

    if not ZIP.exists():
        urllib.request.urlretrieve(URL, ZIP, progreso)
        print()

    random.seed(42)
    with zipfile.ZipFile(ZIP) as z:
        for original, clase in EQUIVALENCIAS.items():
            nombres = sorted(n for n in z.namelist()
                             if n.startswith(f"dataset-resized/{original}/") and n.endswith(".jpg"))
            elegidas = random.sample(nombres, ENTRENAMIENTO + PRUEBA)
            for grupo, lote in (("entrenamiento", elegidas[:ENTRENAMIENTO]),
                                ("prueba", elegidas[ENTRENAMIENTO:])):
                destino = FOTOS_ORIGINALES / grupo / clase
                destino.mkdir(parents=True, exist_ok=True)
                for nombre in lote:
                    (destino / Path(nombre).name).write_bytes(z.read(nombre))
            print(f"  {clase}: {ENTRENAMIENTO} entrenamiento + {PRUEBA} prueba")

    print("\nListo. Ahora ejecuta: python preparar_datos.py")


if __name__ == "__main__":
    main()
