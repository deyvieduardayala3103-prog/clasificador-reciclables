"""HT-01 · Preparación de datos.

1. Limpia las fotos de fotos_originales/ y las guarda en datos/:
   corrige la rotación del celular (EXIF), quita metadatos como el GPS,
   las convierte a JPG RGB y reduce su tamaño.
2. Lee las imágenes de datos/ y genera resultados/inventario.csv con
   archivo, clase, ancho, alto y grupo.
3. Revisa el inventario con Pandas y muestra con NumPy el tamaño del
   arreglo de una imagen.
4. Grafica con Matplotlib la cantidad de fotos por clase y grupo.
5. Avisa si hay fotos casi idénticas entre entrenamiento y prueba.
6. Registra el procesador (CPU/GPU) y el tiempo de ejecución.

Uso:  python preparar_datos.py
"""
import platform
import time

inicio = time.perf_counter()

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from config import (CLASES, DATOS, DIR_RESULTADOS, EXTENSIONES,
                    FOTOS_ORIGINALES, GRUPOS, LADO_MAXIMO)


def limpiar_fotos():
    """Copia las fotos originales a datos/ sin metadatos y bien orientadas."""
    if not FOTOS_ORIGINALES.exists():
        print("No existe fotos_originales/: se usan directamente las fotos de datos/.")
        return 0
    total = 0
    for grupo in GRUPOS:
        for clase in CLASES:
            origen = FOTOS_ORIGINALES / grupo / clase
            destino = DATOS / grupo / clase
            destino.mkdir(parents=True, exist_ok=True)
            if not origen.exists():
                continue
            # Se borran las copias anteriores para que, si mueves una foto de
            # entrenamiento a prueba, no quede duplicada en ambos grupos.
            for vieja in destino.glob("*.jpg"):
                vieja.unlink()
            fotos = [r for r in sorted(origen.iterdir())
                     if r.is_file() and not r.name.startswith(".")]   # omite .gitkeep
            validas = []
            for ruta in fotos:
                if ruta.suffix.lower() in EXTENSIONES:
                    validas.append(ruta)
                else:
                    print(f"  Se omite {grupo}/{clase}/{ruta.name}: formato {ruta.suffix} "
                          "no admitido. Conviértela a JPG o PNG.")
            for i, ruta in enumerate(validas, start=1):
                try:
                    with Image.open(ruta) as img:
                        img = ImageOps.exif_transpose(img)   # rotación correcta
                        img = img.convert("RGB")              # quita canal alfa
                        img.thumbnail((LADO_MAXIMO, LADO_MAXIMO))
                        nombre = f"{clase}_{grupo[:5]}_{i:03d}.jpg"
                        # Guardar sin exif= elimina todos los metadatos (GPS, modelo, fecha)
                        img.save(destino / nombre, "JPEG", quality=90)
                        total += 1
                except OSError as error:
                    print(f"  No se pudo abrir {ruta}: {error}")
    print(f"Fotos limpiadas y copiadas a datos/: {total}")
    return total


def crear_inventario():
    filas = []
    for grupo in GRUPOS:
        for clase in CLASES:
            carpeta = DATOS / grupo / clase
            if not carpeta.exists():
                continue
            for ruta in sorted(carpeta.iterdir()):
                if ruta.suffix.lower() not in EXTENSIONES:
                    continue
                with Image.open(ruta) as img:
                    ancho, alto = img.size
                filas.append({
                    "archivo": ruta.name,
                    "clase": clase,
                    "ancho": ancho,
                    "alto": alto,
                    "grupo": grupo,
                    "ruta": ruta.relative_to(DATOS.parent).as_posix(),
                })
    return pd.DataFrame(filas, columns=["archivo", "clase", "ancho", "alto", "grupo", "ruta"])


def hash_promedio(ruta):
    """Huella de 64 bits: dos fotos casi iguales tienen huellas parecidas."""
    with Image.open(ruta) as img:
        pequeña = np.asarray(img.convert("L").resize((8, 8)), dtype=np.float32)
    return (pequeña > pequeña.mean()).flatten()


def buscar_casi_duplicadas(df, umbral=4):
    """Para cada foto de prueba busca la de entrenamiento más parecida."""
    entrenamiento = df[df.grupo == "entrenamiento"]
    prueba = df[df.grupo == "prueba"]
    huellas_ent = {r: hash_promedio(DATOS.parent / r) for r in entrenamiento.ruta}
    if not huellas_ent:
        return []
    avisos = []
    for r_prueba in prueba.ruta:
        h = hash_promedio(DATOS.parent / r_prueba)
        distancia, r_ent = min((np.count_nonzero(h != h_ent), r_ent)
                               for r_ent, h_ent in huellas_ent.items())
        if distancia <= umbral:
            avisos.append((r_prueba, r_ent))
    return avisos


def detectar_procesador():
    cpu = platform.processor() or platform.machine()
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        gpu = ", ".join(g.name for g in gpus) if gpus else "No disponible"
    except ImportError:
        gpu = "No verificado (TensorFlow no instalado)"
    return cpu, gpu


def graficar(df, ruta_salida):
    tabla = df.pivot_table(index="clase", columns="grupo", values="archivo",
                           aggfunc="count", fill_value=0).reindex(CLASES, fill_value=0)
    tabla = tabla.reindex(columns=GRUPOS, fill_value=0)
    ax = tabla.plot(kind="bar", color=["#1f5fa8", "#f2b705"], figsize=(7, 4.5), rot=0)
    ax.set_title("Cantidad de fotos por clase y grupo")
    ax.set_xlabel("Clase")
    ax.set_ylabel("Número de fotos")
    for contenedor in ax.containers:
        ax.bar_label(contenedor)
    ax.set_ylim(0, max(tabla.to_numpy().max(), 1) * 1.3)
    ax.legend(title="Grupo", loc="upper right")
    plt.tight_layout()
    plt.savefig(ruta_salida, dpi=150)
    plt.close()
    return tabla


def main():
    DIR_RESULTADOS.mkdir(exist_ok=True)
    print("=" * 60)
    print("HT-01 · Preparación de datos")
    print("=" * 60)

    limpiar_fotos()

    df = crear_inventario()
    if df.empty:
        print("\nNo hay imágenes en datos/. Coloca tus fotos en "
              "fotos_originales/<grupo>/<clase>/ y vuelve a ejecutar.")
        return

    ruta_csv = DIR_RESULTADOS / "inventario.csv"
    df.drop(columns="ruta").to_csv(ruta_csv, index=False, encoding="utf-8")
    print(f"\nInventario guardado en {ruta_csv.relative_to(DATOS.parent)}")

    # --- Revisión con Pandas ---
    print("\nPrimeras filas del inventario:")
    print(df.drop(columns="ruta").head().to_string(index=False))
    print("\nFotos por clase y grupo:")
    conteo = pd.crosstab(df.clase, df.grupo, margins=True, margins_name="total")
    print(conteo.to_string())
    print("\nEstadísticas de tamaño (px):")
    print(df[["ancho", "alto"]].describe().round(1).to_string())

    faltantes = []
    for clase in CLASES:
        n_ent = len(df[(df.clase == clase) & (df.grupo == "entrenamiento")])
        n_pru = len(df[(df.clase == clase) & (df.grupo == "prueba")])
        if n_ent + n_pru < 20 or n_pru < 5:
            faltantes.append(f"{clase}: {n_ent} entrenamiento / {n_pru} prueba")
    if faltantes:
        print("\nATENCIÓN: el reto pide al menos 20 fotos por clase y 5 de prueba:")
        for f in faltantes:
            print("  -", f)

    # --- NumPy: tamaño del arreglo de una imagen ---
    ejemplo = DATOS.parent / df.iloc[0].ruta
    with Image.open(ejemplo) as img:
        arreglo = np.asarray(img)
    print(f"\nEjemplo NumPy ({df.iloc[0].archivo}):")
    print(f"  shape = {arreglo.shape}  (alto, ancho, canales)")
    print(f"  dtype = {arreglo.dtype}, mín = {arreglo.min()}, máx = {arreglo.max()}")

    # --- Gráfico ---
    ruta_grafico = DIR_RESULTADOS / "distribucion_clases.png"
    graficar(df, ruta_grafico)
    print(f"\nGráfico guardado en {ruta_grafico.relative_to(DATOS.parent)}")

    # --- Fotos casi idénticas entre grupos ---
    avisos = buscar_casi_duplicadas(df)
    if avisos:
        print("\nATENCIÓN: estas fotos de prueba se parecen mucho a una de entrenamiento.")
        print("Reemplázalas por otra toma (otro fondo, ángulo o luz):")
        for prueba, entrenamiento in avisos:
            print(f"  {prueba}  ~  {entrenamiento}")
    else:
        print("\nNo se encontraron fotos casi idénticas entre entrenamiento y prueba.")

    # --- Procesador y tiempo ---
    cpu, gpu = detectar_procesador()
    duracion = time.perf_counter() - inicio
    registro = (
        f"Sistema operativo: {platform.system()} {platform.release()}\n"
        f"Python: {platform.python_version()}\n"
        f"CPU: {cpu}\n"
        f"GPU: {gpu}\n"
        f"Imágenes procesadas: {len(df)}\n"
        f"Tiempo de ejecución: {duracion:.2f} s\n"
    )
    (DIR_RESULTADOS / "registro_preparacion.txt").write_text(registro, encoding="utf-8")
    print("\n" + registro)


if __name__ == "__main__":
    main()
