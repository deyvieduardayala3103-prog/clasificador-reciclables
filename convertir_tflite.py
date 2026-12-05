"""HT-04 · Conversión del modelo Keras (.h5) a TensorFlow Lite (.tflite).

Genera dos versiones para comparar:
  - modelo.tflite             pesos float32 (misma precisión que Keras)
  - modelo_cuantizado.tflite  cuantización de rango dinámico (~4 veces más liviano),
                              la idea base de TinyML para microcontroladores

Uso:  python convertir_tflite.py
      python convertir_tflite.py modelos/modelo_secuencial.h5
"""
import sys
from pathlib import Path

import tensorflow as tf

from config import DIR_MODELOS, DIR_RESULTADOS

ENTRADA = Path(sys.argv[1]) if len(sys.argv) > 1 else DIR_MODELOS / "modelo_funcional.h5"


def main():
    if not ENTRADA.exists():
        sys.exit(f"No existe {ENTRADA}. Ejecuta antes: python entrenar_modelos.py")

    modelo = tf.keras.models.load_model(ENTRADA)
    print(f"Modelo cargado: {ENTRADA.name} · entrada {modelo.input_shape} · salida {modelo.output_shape}")

    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    normal = convertidor.convert()
    (DIR_MODELOS / "modelo.tflite").write_bytes(normal)

    convertidor = tf.lite.TFLiteConverter.from_keras_model(modelo)
    convertidor.optimizations = [tf.lite.Optimize.DEFAULT]
    cuantizado = convertidor.convert()
    (DIR_MODELOS / "modelo_cuantizado.tflite").write_bytes(cuantizado)

    resumen = (
        f"TensorFlow {tf.__version__}\n"
        f"Origen: {ENTRADA.name} ({ENTRADA.stat().st_size / 1e6:.2f} MB)\n"
        f"modelo.tflite: {len(normal) / 1e6:.2f} MB (float32)\n"
        f"modelo_cuantizado.tflite: {len(cuantizado) / 1e6:.2f} MB (rango dinámico, int8 en pesos)\n"
    )
    DIR_RESULTADOS.mkdir(exist_ok=True)
    (DIR_RESULTADOS / "registro_conversion_tflite.txt").write_text(resumen, encoding="utf-8")
    print(resumen)


if __name__ == "__main__":
    main()
