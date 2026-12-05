"""HT-03 · Conversión Keras HDF5 (.h5) -> TensorFlow.js (model.json + pesos .bin).

Ejecuta el convertidor oficial de tensorflowjs, equivalente al comando:

    tensorflowjs_converter --input_format keras modelos/modelo_funcional.h5 web/modelo_tfjs

¿Por qué este script? En Windows, `tensorflowjs_converter` falla al iniciar
porque intenta importar tensorflow_decision_forests y jax, que no tienen
versión para Windows (y tensorflow_hub, que a veces falla al importarse).
Ninguno de ellos se usa al convertir un modelo Keras .h5, así que aquí se
reemplazan por módulos vacíos y luego se llama al mismo convertidor oficial.

Uso:  python convertir_tfjs.py
      python convertir_tfjs.py modelos/modelo_secuencial.h5
"""
import importlib.util
import json
import platform
import sys
import types
from pathlib import Path

from config import DIR_MODELOS, DIR_RESULTADOS, DIR_WEB, RAIZ

ENTRADA = Path(sys.argv[1]) if len(sys.argv) > 1 else DIR_MODELOS / "modelo_funcional.h5"
SALIDA = DIR_WEB / "modelo_tfjs"


def relativa(ruta):
    try:
        return Path(ruta).resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        return str(ruta)


def modulo_vacio(nombre):
    if importlib.util.find_spec(nombre.split(".")[0]) is None:
        sys.modules[nombre] = types.ModuleType(nombre)
        return True
    return False


def preparar_importaciones():
    sustituidos = []
    if modulo_vacio("tensorflow_decision_forests"):
        sustituidos.append("tensorflow_decision_forests")
    try:
        import tensorflow_hub  # noqa: F401
    except Exception:  # no instalado o incompatible
        sys.modules["tensorflow_hub"] = types.ModuleType("tensorflow_hub")
        sustituidos.append("tensorflow_hub")
    if importlib.util.find_spec("jax") is None:
        jax = types.ModuleType("jax")
        experimental = types.ModuleType("jax.experimental")
        experimental.jax2tf = types.ModuleType("jax.experimental.jax2tf")
        jax.experimental = experimental
        sys.modules.update({"jax": jax, "jax.experimental": experimental,
                            "jax.experimental.jax2tf": experimental.jax2tf})
        sustituidos.append("jax")
    return sustituidos


def main():
    if not ENTRADA.exists():
        sys.exit(f"No existe {ENTRADA}. Ejecuta antes: python entrenar_modelos.py")

    sustituidos = preparar_importaciones()
    import tensorflow as tf
    import tensorflowjs
    from tensorflowjs.converters import converter

    SALIDA.mkdir(parents=True, exist_ok=True)
    argumentos = ["--input_format", "keras", str(ENTRADA), str(SALIDA)]
    # Rutas relativas solo para mostrar el comando de forma legible
    mostrado = ["--input_format", "keras", relativa(ENTRADA), relativa(SALIDA)]
    print("Ejecutando: tensorflowjs_converter " + " ".join(mostrado))
    converter.convert(argumentos)

    archivos = sorted(p.name for p in SALIDA.iterdir())
    tamano = sum(p.stat().st_size for p in SALIDA.iterdir()) / 1e6
    with open(SALIDA / "model.json", encoding="utf-8") as f:
        formato = json.load(f).get("format")

    registro = (
        f"Comando: tensorflowjs_converter {' '.join(mostrado)}\n"
        f"Ejecutado mediante: python convertir_tfjs.py\n"
        f"Sistema: {platform.system()} {platform.release()} · Python {platform.python_version()}\n"
        f"tensorflow {tf.__version__} · tensorflowjs {tensorflowjs.__version__}\n"
        f"Módulos sustituidos por vacíos: {', '.join(sustituidos) or 'ninguno'}\n"
        f"Entrada (Python): {ENTRADA.name} (HDF5)\n"
        f"Salida (navegador): formato {formato}, {tamano:.1f} MB\n"
        f"Archivos: {', '.join(archivos)}\n"
    )
    DIR_RESULTADOS.mkdir(exist_ok=True)
    (DIR_RESULTADOS / "registro_conversion_tfjs.txt").write_text(registro, encoding="utf-8")
    print("\n" + registro)


if __name__ == "__main__":
    main()
