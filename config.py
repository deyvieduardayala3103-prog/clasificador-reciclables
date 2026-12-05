"""Configuración compartida por todos los scripts del proyecto.

Tener estos valores en un solo lugar garantiza que la preparación,
el entrenamiento, la web y TensorFlow Lite usen exactamente el mismo
tamaño de imagen y el mismo orden de clases.
"""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent

# Carpetas
FOTOS_ORIGINALES = RAIZ / "fotos_originales"   # fotos del celular (NO se suben a GitHub)
DATOS = RAIZ / "datos"                          # fotos limpias, sin metadatos
DIR_ENTRENAMIENTO = DATOS / "entrenamiento"
DIR_PRUEBA = DATOS / "prueba"
DIR_MODELOS = RAIZ / "modelos"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_WEB = RAIZ / "web"
DIR_REGRESION = RAIZ / "datos_regresion"

GRUPOS = ["entrenamiento", "prueba"]

# Orden alfabético: es el mismo que asigna image_dataset_from_directory.
CLASES = ["metal", "papel", "plastico"]

# Tamaño de entrada del modelo (MobileNetV2).
ALTO, ANCHO = 224, 224

# Las fotos limpias se guardan con este lado mayor (reduce el peso del repo).
LADO_MAXIMO = 800

EXTENSIONES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SEMILLA = 42
