# Clasificador de materiales reciclables · PIAD-528

Trabajo integrador del curso **Taller de Desarrollo de Aplicaciones con Machine Learning** (SENATI, CFP Huánuco, V semestre).
Autor: **Deyvi Eduard Ayala Soto** · Instructor: Ing. Darwin Uzuriaga Claudio

La aplicación recibe la foto de un objeto y predice si es **papel**, **plástico** o **metal**. El mismo modelo se usa en Python (Keras), en el navegador (TensorFlow.js) y en inferencia local (OpenCV + TensorFlow Lite).

## Estructura

```
clasificador_reciclables/
├── config.py               Tamaño de imagen, orden de clases y rutas (compartido)
├── preparar_datos.py       HT-01 · limpieza de fotos, inventario CSV y gráfico
├── entrenar_modelos.py     HT-02 · modelos secuencial y funcional, matriz de confusión
├── regresion_lineal.py     HT-02 · regresión lineal hojas vs. peso
├── convertir_tfjs.py       HT-03 · .h5 -> TensorFlow.js
├── convertir_tflite.py     HT-04 · .h5 -> .tflite
├── inferencia_tflite.py    HT-04 · inferencia con OpenCV + TFLite
├── descargar_prueba_trashnet.py  Solo para probar el flujo con fotos públicas (no se entrega)
├── datos/                  Fotos limpias (entrenamiento/ y prueba/, una carpeta por clase)
├── datos_regresion/        hojas_peso.csv con mis mediciones
├── modelos/                .h5, .tflite y etiquetas
├── resultados/             CSV, gráficos y registros de ejecución
├── web/                    index.html (HTML, CSS y JS en un archivo), etiquetas.json, modelo_tfjs/
└── requirements.txt
```

`fotos_originales/` (fotos tal como salen del celular) no se sube a GitHub porque puede contener ubicación GPS. El script de preparación genera en `datos/` copias sin metadatos.

## 1. Entorno en Visual Studio Code (Windows)

Abre la carpeta del proyecto en VS Code y, en la terminal integrada (PowerShell):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Luego `Ctrl+Shift+P` → **Python: Select Interpreter** → `.venv\Scripts\python.exe`.

Si PowerShell no permite activar el entorno: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 2. Ejecución paso a paso

### HT-01 · Preparar los datos
Coloca las fotos en `fotos_originales/entrenamiento/<clase>/` y `fotos_originales/prueba/<clase>/` (mínimo 20 por clase, 5 de ellas en prueba).

```powershell
python preparar_datos.py
```
Genera `resultados/inventario.csv`, `resultados/distribucion_clases.png` y `resultados/registro_preparacion.txt` (CPU/GPU y tiempo).

### HT-02 · Entrenar y evaluar
```powershell
python entrenar_modelos.py
python regresion_lineal.py
```
La primera ejecución descarga los pesos de MobileNetV2 (requiere internet).
El entrenamiento tiene dos fases: primero con MobileNetV2 congelada y luego un ajuste fino de sus últimas 30 capas. El ajuste fino solo se conserva si mejora la pérdida en validación (las fotos de prueba no se usan para decidir).

Opciones: `--epocas 40` (fase 1), `--epocas-ajuste 20` (fase 2), `--sin-ajuste-fino`.

Antes de la regresión, llena `datos_regresion/hojas_peso.csv` con tus pesadas.

### HT-03 · TensorFlow.js y página web
Instala el convertidor sin dependencias (en Windows algunas no existen) y convierte:

```powershell
python -m pip install --no-deps tensorflowjs==4.17.0
python convertir_tfjs.py
```
`convertir_tfjs.py` ejecuta el convertidor oficial con
`tensorflowjs_converter --input_format keras modelos/modelo_funcional.h5 web/modelo_tfjs`
y guarda el comando y las versiones en `resultados/registro_conversion_tfjs.txt`.

Servir la página:
```powershell
cd web
python -m http.server 8000
```
Abrir `http://localhost:8000/`. Para detener el servidor: `Ctrl+C`.

### HT-04 · OpenCV + TensorFlow Lite
```powershell
python convertir_tflite.py
python inferencia_tflite.py
python inferencia_tflite.py --modelo modelos/modelo_cuantizado.tflite
```

## Prueba rápida con fotos públicas (opcional)

Para comprobar que todo funciona antes de tomar tus fotos, haz una copia del proyecto sin `.venv` y usa TrashNet:

```powershell
robocopy . ..\prueba_trashnet /E /XD .venv
cd ..\prueba_trashnet
python descargar_prueba_trashnet.py
```

Luego sigue los pasos de HT-01 a HT-04 en esa copia. No mezcles esas fotos con el proyecto que vas a entregar: el reto exige fotos propias.

## Formatos del modelo

| Formato | Archivo | Dónde se usa |
|---|---|---|
| HDF5 (Keras) | `modelos/modelo_funcional.h5` | Python: entrenamiento y evaluación |
| TensorFlow.js (layers-model) | `web/modelo_tfjs/model.json` + `*.bin` | Navegador |
| TensorFlow Lite | `modelos/modelo.tflite`, `modelos/modelo_cuantizado.tflite` | Inferencia local / dispositivos |

Teachable Machine hace este mismo flujo internamente: entrena en el navegador y exporta `model.json` + pesos + `metadata.json` con las etiquetas.

## Preprocesamiento (igual en todas partes)

Foto RGB → 224×224 (bilineal) → valores 0–255 en float32. La capa `Rescaling` dentro del modelo la lleva a [-1, 1].
Orden de etiquetas: `["metal", "papel", "plastico"]`.
