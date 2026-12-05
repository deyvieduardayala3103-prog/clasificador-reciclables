"""HT-02 · Entrenamiento y evaluación de dos redes neuronales.

Se entrena el mismo clasificador (papel, plástico, metal) con las dos
API de Keras:
  - Modelo SECUENCIAL  (tf.keras.Sequential)
  - Modelo FUNCIONAL   (tf.keras.Model con Input -> capas -> salida)

Ambos usan transferencia de aprendizaje con MobileNetV2 (preentrenada en
ImageNet) porque con pocas fotos por clase una red entrenada desde cero no
suele llegar a la meta del 85 %. El entrenamiento tiene dos fases:
  1. Base congelada: solo se entrena la capa de salida (tasa 1e-3).
  2. Ajuste fino: se descongelan las últimas capas de MobileNetV2 y se
     entrena con una tasa muy baja (1e-5). Esta fase solo se conserva si
     mejora la pérdida en VALIDACIÓN; los datos de prueba nunca se usan
     para decidir.

El modelo recibe la imagen RGB de 224x224 con valores de 0 a 255; la capa
Rescaling interna la lleva a [-1, 1]. Así la web y OpenCV solo tienen que
redimensionar la foto, sin normalizar por su cuenta.

Uso:  python entrenar_modelos.py
      python entrenar_modelos.py --epocas 40 --epocas-ajuste 20
      python entrenar_modelos.py --sin-ajuste-fino
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)

from config import (ALTO, ANCHO, CLASES, DIR_ENTRENAMIENTO, DIR_MODELOS,
                    DIR_PRUEBA, DIR_RESULTADOS, DIR_WEB, SEMILLA)

META = 0.85
LOTE = 8
CAPAS_AJUSTE = 30        # últimas capas de MobileNetV2 que se descongelan
FORMA = (ALTO, ANCHO, 3)


def cargar_datos():
    """Misma división para ambos modelos: la semilla fija el reparto."""
    entrenamiento, validacion = tf.keras.utils.image_dataset_from_directory(
        DIR_ENTRENAMIENTO, validation_split=0.2, subset="both", seed=SEMILLA,
        image_size=(ALTO, ANCHO), batch_size=LOTE, class_names=CLASES,
        label_mode="int")
    prueba = tf.keras.utils.image_dataset_from_directory(
        DIR_PRUEBA, image_size=(ALTO, ANCHO), batch_size=LOTE,
        class_names=CLASES, label_mode="int", shuffle=False)

    # Aumento de datos solo en entrenamiento (fuera del modelo, para que la
    # conversión a TensorFlow.js y TFLite sea limpia).
    aumento = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.2),
    ])
    entrenamiento = entrenamiento.map(
        lambda x, y: (tf.clip_by_value(aumento(x, training=True), 0, 255), y),
        num_parallel_calls=tf.data.AUTOTUNE)
    return (entrenamiento.prefetch(tf.data.AUTOTUNE),
            validacion.cache().prefetch(tf.data.AUTOTUNE),
            prueba)


def base_mobilenet(pesos, **kwargs):
    base = tf.keras.applications.MobileNetV2(
        include_top=False, weights=pesos, input_shape=FORMA, **kwargs)
    return base


def crear_secuencial(pesos):
    tf.keras.utils.set_random_seed(SEMILLA)
    base = base_mobilenet(pesos)
    base.trainable = False
    modelo = tf.keras.Sequential([
        tf.keras.Input(shape=FORMA),
        tf.keras.layers.Rescaling(1 / 127.5, offset=-1),
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(len(CLASES), activation="softmax"),
    ], name="modelo_secuencial")
    return modelo


def crear_funcional(pesos):
    tf.keras.utils.set_random_seed(SEMILLA)
    entradas = tf.keras.Input(shape=FORMA, name="imagen")
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1, name="escala")(entradas)
    # input_tensor deja todas las capas de MobileNetV2 en un solo grafo plano,
    # que TensorFlow.js convierte sin problemas.
    base = base_mobilenet(pesos, input_tensor=x)
    for capa in base.layers:
        capa.trainable = False
    x = tf.keras.layers.GlobalAveragePooling2D(name="promedio_global")(base.output)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    salidas = tf.keras.layers.Dense(len(CLASES), activation="softmax", name="clase")(x)
    return tf.keras.Model(entradas, salidas, name="modelo_funcional")


class GuardarMejores(tf.keras.callbacks.Callback):
    """Guarda en memoria los pesos de la época con menor val_loss y los
    restaura al terminar (funciona aunque no haya parada temprana)."""

    def __init__(self):
        super().__init__()
        self.mejor = np.inf
        self.pesos = None

    def on_epoch_end(self, epoca, logs=None):
        valor = (logs or {}).get("val_loss")
        if valor is not None and valor < self.mejor:
            self.mejor = valor
            self.pesos = self.model.get_weights()

    def on_train_end(self, logs=None):
        if self.pesos is not None:
            self.model.set_weights(self.pesos)


def entrenar_fase(modelo, entrenamiento, validacion, epocas, tasa, paciencia):
    modelo.compile(optimizer=tf.keras.optimizers.Adam(tasa),
                   loss="sparse_categorical_crossentropy",
                   metrics=["accuracy"])
    mejores = GuardarMejores()
    parada = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia)
    historia = modelo.fit(entrenamiento, validation_data=validacion,
                          epochs=epocas, callbacks=[parada, mejores], verbose=2)
    return historia.history, mejores.mejor


def capas_mobilenet(modelo):
    """Devuelve las capas de MobileNetV2 dentro de cualquiera de los dos modelos."""
    anidadas = [c for c in modelo.layers if isinstance(c, tf.keras.Model)]
    if anidadas:                       # secuencial: MobileNetV2 es una sola capa
        return anidadas[0].layers
    propias = {"imagen", "escala", "promedio_global", "dropout", "clase"}
    return [c for c in modelo.layers
            if c.name not in propias and not isinstance(c, tf.keras.layers.InputLayer)]


def preparar_ajuste_fino(modelo):
    for capa in modelo.layers:
        if isinstance(capa, tf.keras.Model):
            capa.trainable = True      # en el secuencial permite decidir capa por capa
    capas = capas_mobilenet(modelo)
    for capa in capas:
        capa.trainable = False
    for capa in capas[-CAPAS_AJUSTE:]:
        # BatchNormalization se deja congelada para no dañar sus estadísticas
        if not isinstance(capa, tf.keras.layers.BatchNormalization):
            capa.trainable = True


def contar_entrenables(modelo):
    return int(sum(np.prod(v.shape) for v in modelo.trainable_weights))


def evaluar(modelo, prueba):
    y_real = np.concatenate([y.numpy() for _, y in prueba])
    probabilidades = modelo.predict(prueba, verbose=0)
    y_pred = probabilidades.argmax(axis=1)
    return y_real, y_pred, probabilidades


def graficar_curvas(historias, ruta):
    """historias[nombre] = (historial unido de ambas fases, época donde empieza el ajuste)."""
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4))
    colores = {"Secuencial": "#1f5fa8", "Funcional": "#d98b00"}
    for nombre, (h, inicio_ajuste) in historias.items():
        color = colores.get(nombre)
        ejes[0].plot(h["accuracy"], color=color, label=f"{nombre} entrenamiento")
        ejes[0].plot(h["val_accuracy"], "--", color=color, label=f"{nombre} validación")
        ejes[1].plot(h["loss"], color=color, label=f"{nombre} entrenamiento")
        ejes[1].plot(h["val_loss"], "--", color=color, label=f"{nombre} validación")
        if inicio_ajuste is not None:
            for eje in ejes:
                eje.axvline(inicio_ajuste - 0.5, color=color, alpha=.35, linestyle=":")
    ejes[0].set_title("Exactitud por época (línea punteada: inicio del ajuste fino)")
    ejes[1].set_title("Pérdida por época")
    for eje in ejes:
        eje.set_xlabel("Época")
        eje.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


def graficar_matrices(matrices, ruta):
    fig, ejes = plt.subplots(1, len(matrices), figsize=(5.5 * len(matrices), 4.8))
    for eje, (nombre, (cm, exactitud)) in zip(np.atleast_1d(ejes), matrices.items()):
        ConfusionMatrixDisplay(cm, display_labels=CLASES).plot(
            ax=eje, cmap="Blues", colorbar=False)
        eje.set_title(f"{nombre}\nexactitud en prueba = {exactitud:.1%}")
        eje.set_xlabel("Clase predicha")
        eje.set_ylabel("Clase real")
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epocas", type=int, default=30,
                        help="Épocas máximas de la fase 1 (base congelada).")
    parser.add_argument("--epocas-ajuste", type=int, default=15,
                        help="Épocas máximas de la fase 2 (ajuste fino).")
    parser.add_argument("--sin-ajuste-fino", action="store_true",
                        help="Entrena solo la fase 1.")
    parser.add_argument("--sin-imagenet", action="store_true",
                        help="Solo para pruebas sin internet: pesos aleatorios.")
    args = parser.parse_args()
    pesos = None if args.sin_imagenet else "imagenet"

    DIR_MODELOS.mkdir(exist_ok=True)
    DIR_RESULTADOS.mkdir(exist_ok=True)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow {tf.__version__} · GPU: {gpus if gpus else 'no disponible (CPU)'}")
    print(f"Orden de etiquetas: {CLASES}")

    entrenamiento, validacion, prueba = cargar_datos()
    archivos_prueba = prueba.file_paths

    constructores = {"Secuencial": crear_secuencial, "Funcional": crear_funcional}
    historias, matrices, filas, predicciones = {}, {}, [], []

    for nombre, crear in constructores.items():
        print("\n" + "=" * 60 + f"\nModelo {nombre}\n" + "=" * 60)
        modelo = crear(pesos)
        inicio = time.perf_counter()

        print("\nFase 1: base congelada")
        entrenables_fase1 = contar_entrenables(modelo)
        historial, val_loss_fase1 = entrenar_fase(
            modelo, entrenamiento, validacion, args.epocas, 1e-3, paciencia=8)
        epocas_fase1 = len(historial["loss"])
        inicio_ajuste, ajuste_aplicado = None, "no"

        if not args.sin_ajuste_fino:
            print(f"\nFase 2: ajuste fino de las últimas {CAPAS_AJUSTE} capas de MobileNetV2")
            pesos_fase1 = modelo.get_weights()
            preparar_ajuste_fino(modelo)
            historial_ajuste, val_loss_ajuste = entrenar_fase(
                modelo, entrenamiento, validacion, args.epocas_ajuste, 1e-5, paciencia=5)
            inicio_ajuste = epocas_fase1
            for clave in historial:
                historial[clave] = historial[clave] + historial_ajuste[clave]
            if val_loss_ajuste < val_loss_fase1:
                ajuste_aplicado = "sí"
                print(f"Ajuste fino conservado: val_loss {val_loss_fase1:.4f} -> {val_loss_ajuste:.4f}")
            else:
                modelo.set_weights(pesos_fase1)
                print(f"Ajuste fino descartado (val_loss {val_loss_ajuste:.4f} no mejora "
                      f"{val_loss_fase1:.4f}); se conservan los pesos de la fase 1.")
        duracion = time.perf_counter() - inicio
        _, exactitud_val = modelo.evaluate(validacion, verbose=0)

        y_real, y_pred, prob = evaluar(modelo, prueba)

        exactitud = accuracy_score(y_real, y_pred)
        cm = confusion_matrix(y_real, y_pred, labels=range(len(CLASES)))
        print(f"\nExactitud en prueba: {exactitud:.2%}  (meta {META:.0%})")
        print("Matriz de confusión (filas = real, columnas = predicha):")
        print(pd.DataFrame(cm, index=CLASES, columns=CLASES).to_string())
        print(classification_report(y_real, y_pred, target_names=CLASES,
                                    zero_division=0))

        ruta_h5 = DIR_MODELOS / f"modelo_{nombre.lower()}.h5"
        modelo.save(ruta_h5, include_optimizer=False)   # sin estado del optimizador: archivo más liviano
        print(f"Modelo guardado en {ruta_h5.name}")

        historias[nombre] = (historial, inicio_ajuste)
        matrices[nombre] = (cm, exactitud)
        filas.append({
            "modelo": nombre,
            "parametros_totales": modelo.count_params(),
            "entrenables_fase1": entrenables_fase1,
            "epocas_fase1": epocas_fase1,
            "epocas_ajuste": len(historial["loss"]) - epocas_fase1,
            "ajuste_fino_aplicado": ajuste_aplicado,
            "tiempo_entrenamiento_s": round(duracion, 1),
            "exactitud_validacion": round(float(exactitud_val), 4),
            "exactitud_prueba": round(exactitud, 4),
            "aciertos_prueba": int((y_real == y_pred).sum()),
            "total_prueba": len(y_real),
            "cumple_meta_85": "sí" if exactitud >= META else "no",
        })
        for ruta, real, pred, p in zip(archivos_prueba, y_real, y_pred, prob):
            predicciones.append({
                "modelo": nombre, "archivo": ruta.replace("\\", "/").split("/")[-1],
                "clase_real": CLASES[real], "clase_predicha": CLASES[pred],
                "puntuacion": round(float(p[pred]), 4),
                "acierto": "sí" if real == pred else "no"})

    comparacion = pd.DataFrame(filas)
    comparacion.to_csv(DIR_RESULTADOS / "comparacion_modelos.csv", index=False)
    pd.DataFrame(predicciones).to_csv(DIR_RESULTADOS / "predicciones_prueba.csv", index=False)
    graficar_curvas(historias, DIR_RESULTADOS / "curvas_entrenamiento.png")
    graficar_matrices(matrices, DIR_RESULTADOS / "matrices_confusion.png")

    # Etiquetas en el orden del entrenamiento (las usan la web y TFLite)
    etiquetas = json.dumps(CLASES, ensure_ascii=False, indent=2)
    (DIR_MODELOS / "etiquetas.json").write_text(etiquetas, encoding="utf-8")
    (DIR_MODELOS / "etiquetas.txt").write_text("\n".join(CLASES), encoding="utf-8")
    DIR_WEB.mkdir(exist_ok=True)
    (DIR_WEB / "etiquetas.json").write_text(etiquetas, encoding="utf-8")

    print("\n" + "=" * 60 + "\nComparación de modelos\n" + "=" * 60)
    print(comparacion.to_string(index=False))
    if (comparacion.exactitud_prueba < META).any():
        print("\nAlgún modelo quedó por debajo del 85 %. Mejoras concretas posibles:\n"
              "  - Tomar más fotos de la clase con más errores (ver la matriz).\n"
              "  - Variar más fondos e iluminación en entrenamiento.\n"
              "  - Revisar que las fotos de prueba estén en la carpeta de su clase.")
    print("\nArchivos generados en resultados/: comparacion_modelos.csv, "
          "predicciones_prueba.csv, curvas_entrenamiento.png, matrices_confusion.png")


if __name__ == "__main__":
    main()
