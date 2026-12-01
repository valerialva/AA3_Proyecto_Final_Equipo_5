# AA3_Proyecto_Final_Equipo_5

Proyecto final de Aprendizaje Automático III (Universidad Iberoamericana León, grupo A7).
Equipo 5: Diana Valeria Estrada Alvarez, Paula Fernanda Rayas López y Andrea Paola Reyes Echeveste.

## Qué hace

Sistema de reportes ciudadanos de contaminación por basura. A partir de una foto y un mensaje libre:

1. **Visión:** YOLOv8n-seg (ajustado con TACO) segmenta la basura y SegFormer-b2 (ADE20K) segmenta el suelo; se calcula el porcentaje de contaminación del suelo. Regla: si suelo ∪ basura ocupa 5 % o más de la foto, el porcentaje es sobre el suelo; si no, sobre la foto completa.
2. **Lenguaje:** Qwen2.5-0.5B-Instruct con LoRA devuelve una ficha JSON (fecha, lugar, porcentaje, comentario, urgencia).
3. **Informe:** informe en Markdown y CSV ordenado por urgencia. Una persona debe revisarlo antes de actuar.

## Contenido del repositorio

| Archivo | Descripción |
|---|---|
| `01_preparacion_datos_TACO.ipynb` | Convierte TACO (COCO) a formato YOLO con una clase y genera `taco_yolo.zip` |
| `02_entrenamiento.ipynb` | Ajusta YOLOv8n-seg y evalúa en la prueba (visión) |
| `03_lenguaje_lora.ipynb` | Datos sintéticos, LoRA, evaluación, análisis de errores, integración con visión e informe |
| `demo_gradio.py` | Demostración (foto + queja → ficha JSON → informe) sin repetir el entrenamiento |
| `best.pt` | Pesos de visión (6.8 MB) que usa la demostración |
| `lora_ficha_basura/` | Adaptador LoRA de lenguaje (35 MB) |
| `resultados_lenguaje/` | Conjuntos sintéticos (`.jsonl`), predicciones de la prueba, tabla de evaluación e intervalos de Wilson |
| `resultados_vision/` | CSV de resultados de visión (porcentajes de contaminación de la prueba, con la regla final) |
| `figuras/` | Curvas, ejemplos y análisis de errores |

## Orden de ejecución

1. `01_preparacion_datos_TACO.ipynb` → genera `taco_yolo.zip`.
2. `02_entrenamiento.ipynb` → **no usar "Ejecutar todo"**: volvería a entrenar y sobrescribiría `trash_seg_v1`. Para solo evaluar, cargar `best.pt` y ejecutar las celdas de evaluación y análisis.
3. `03_lenguaje_lora.ipynb` → genera datos, entrena LoRA, evalúa y arma el informe. Lee `best.pt` y `resultados_vision/contaminacion_test_regla.csv` de la carpeta del cuaderno (en Colab, de `MyDrive/proyectoML-TACO`) y guarda el adaptador en `lora_ficha_basura/`. Tarda unos 5 min en entrenar y 30 a 40 min en evaluar con una GPU de 8 GB.
4. `python demo_gradio.py` → abre la demostración en http://127.0.0.1:7860 con `best.pt` y `lora_ficha_basura/` de esta carpeta.

## Video de la demostración

[Demo en YouTube (2 min)](https://youtu.be/YpJ8t3e45vY): foto + queja → ficha JSON → informe, con `python demo_gradio.py`.

## Datos

- **TACO** (Proença y Simões, 2020), espejo de Kaggle `kneroma/tacotrashdataset`. Anotaciones CC BY 4.0; las imágenes conservan la licencia de Flickr. No se incluyen en el repositorio; el cuaderno 01 las descarga y las prepara.
- **Reportes sintéticos** para lenguaje: se generan en el cuaderno de lenguaje con semilla fija.

## Entorno

- **Visión** (cuadernos 01 y 02): Google Colab, Python 3.13, torch 2.11.0, ultralytics 8.4.162, GPU NVIDIA T4.
- **Lenguaje** (cuaderno 03 y demo): equipo local con GPU NVIDIA GeForce RTX 4060 (8 GB), Python 3.12, torch 2.11.0+cu128, transformers 5.24.1, peft 0.22.0, accelerate 1.16.0, ultralytics 8.4.224, gradio 6.32.0.

```bash
pip install ultralytics transformers peft accelerate gradio
```

## Resultados principales (prueba)

- Visión, máscaras: precisión 0.623, recall 0.466, mAP50 0.494, mAP50-95 0.344. IoU de píxeles 0.080 → 0.655 y error del porcentaje 4.89 → 2.04 puntos frente a la línea base sin ajuste.
- Lenguaje (100 reportes sintéticos de prueba, evaluados una sola vez, promedio de acierto de los cinco campos): 0.5B + LoRA 99.4 %, 1.5B con instrucción larga 68.6 %, 0.5B sin ajuste 33.0 %. El modelo propio acierta urgencia en 100 de 100 y fecha en 97 de 100. Los datos son sintéticos, así que estas cifras no demuestran desempeño con mensajes reales.

## Limitaciones

Los reportes de lenguaje son sintéticos y 96 de los 100 porcentajes de la prueba también aparecen en el entrenamiento (salen del mismo grupo de valores de visión); el porcentaje sobre el suelo no se puede validar (TACO no tiene etiquetas de suelo); la basura pequeña se pierde (recall 0.466); las fotos pueden mostrar rostros, placas o ubicaciones. Una persona debe validar cada reporte.
