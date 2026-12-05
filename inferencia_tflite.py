"""HT-04 · Inferencia local con OpenCV + TensorFlow Lite.

Sin argumentos prueba la primera imagen reservada de cada clase
(datos/prueba/<clase>/) y guarda resultados/pruebas_tflite.csv.
También acepta rutas de imágenes concretas.

Uso:  python inferencia_tflite.py
      python inferencia_tflite.py ruta/foto1.jpg ruta/foto2.jpg
      python inferencia_tflite.py --modelo modelos/modelo_cuantizado.tflite
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf

from config import ALTO, ANCHO, CLASES, DIR_MODELOS, DIR_PRUEBA, DIR_RESULTADOS, EXTENSIONES


def cargar_etiquetas():
    ruta = DIR_MODELOS / "etiquetas.json"
    if ruta.exists():
        return json.loads(ruta.read_text(encoding="utf-8"))
    return CLASES


def preparar_imagen(ruta):
    """Lee con OpenCV y deja la imagen como la vio el modelo al entrenar."""
    imagen = cv2.imread(str(ruta))   # OpenCV lee en BGR
    if imagen is None:
        return None
    imagen = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)                 # BGR -> RGB
    imagen = cv2.resize(imagen, (ANCHO, ALTO), interpolation=cv2.INTER_LINEAR)
    # Valores 0-255 en float32: la capa Rescaling del modelo hace la escala a [-1, 1]
    return np.expand_dims(imagen.astype(np.float32), axis=0)       # (1, 224, 224, 3)


def imagenes_por_defecto():
    rutas = []
    for clase in CLASES:
        carpeta = DIR_PRUEBA / clase
        fotos = sorted(p for p in carpeta.glob("*") if p.suffix.lower() in EXTENSIONES) \
            if carpeta.exists() else []
        if fotos:
            rutas.append(fotos[0])
        else:
            print(f"No hay fotos de prueba en {carpeta}")
    return rutas


def clase_real_de(ruta):
    padre = Path(ruta).parent.name
    return padre if padre in CLASES else "desconocida"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("imagenes", nargs="*")
    parser.add_argument("--modelo", default=str(DIR_MODELOS / "modelo.tflite"))
    args = parser.parse_args()

    ruta_modelo = Path(args.modelo)
    if not ruta_modelo.exists():
        raise SystemExit(f"No existe {ruta_modelo}. Ejecuta antes: python convertir_tflite.py")

    interprete = tf.lite.Interpreter(model_path=str(ruta_modelo))
    interprete.allocate_tensors()
    entrada = interprete.get_input_details()[0]
    salida = interprete.get_output_details()[0]
    etiquetas = cargar_etiquetas()
    print(f"Modelo: {ruta_modelo.name} · entrada {entrada['shape']} {entrada['dtype'].__name__}")
    print(f"Etiquetas: {etiquetas}\n")

    # Calentamiento: la primera inferencia es más lenta y no representa el tiempo real
    interprete.set_tensor(entrada["index"], np.zeros(entrada["shape"], dtype=np.float32))
    interprete.invoke()

    rutas = [Path(r) for r in args.imagenes] or imagenes_por_defecto()
    filas = []
    for ruta in rutas:
        tensor = preparar_imagen(ruta)
        if tensor is None:
            print(f"ERROR: no se pudo abrir la imagen '{ruta}'. "
                  "Revisa que la ruta exista y que sea un archivo JPG o PNG válido.")
            continue
        inicio = time.perf_counter()
        interprete.set_tensor(entrada["index"], tensor)
        interprete.invoke()
        probabilidades = interprete.get_tensor(salida["index"])[0]
        ms = (time.perf_counter() - inicio) * 1000

        indice = int(np.argmax(probabilidades))
        real = clase_real_de(ruta)
        fila = {
            "imagen": ruta.name,
            "clase_real": real,
            "resultado": etiquetas[indice],
            "puntuacion": round(float(probabilidades[indice]), 4),
            "acierto": "sí" if real == etiquetas[indice] else "no",
            "tiempo_inferencia_ms": round(ms, 2),
        }
        filas.append(fila)
        detalle = "  ".join(f"{e}={p:.2f}" for e, p in zip(etiquetas, probabilidades))
        print(f"{ruta.name}: real={real} -> {fila['resultado']} "
              f"({fila['puntuacion']:.1%}) en {ms:.1f} ms  [{detalle}]")

    if filas:
        tabla = pd.DataFrame(filas)
        print("\n" + tabla.to_string(index=False))
        DIR_RESULTADOS.mkdir(exist_ok=True)
        nombre = "pruebas_tflite.csv" if ruta_modelo.name == "modelo.tflite" \
            else f"pruebas_{ruta_modelo.stem}.csv"
        tabla.to_csv(DIR_RESULTADOS / nombre, index=False)
        print(f"\nResultados guardados en resultados/{nombre}")


if __name__ == "__main__":
    main()
