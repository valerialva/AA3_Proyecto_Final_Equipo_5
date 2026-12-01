"""Demostración: foto + queja -> ficha JSON -> informe.

Uso (desde la carpeta del repositorio):
    python demo_gradio.py
y abrir http://127.0.0.1:7860

Necesita: best.pt (visión) y lora_ficha_basura/ (adaptador de lenguaje) junto a este archivo.
Es el mismo flujo del cuaderno 03_lenguaje_lora.ipynb, sin entrenamiento ni evaluación.
"""
import json
import os
import re
from datetime import date
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
from peft import PeftModel
from PIL import Image, ImageOps
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          SegformerForSemanticSegmentation, SegformerImageProcessor)
from ultralytics import YOLO

AQUI = Path(__file__).resolve().parent
RUTA_YOLO = AQUI / "best.pt"
RUTA_LORA = AQUI / "lora_ficha_basura"
for r in (RUTA_YOLO, RUTA_LORA):
    assert r.exists(), f"No se encontró {r}"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMGSZ = 1024
MIN_SUELO = 0.05          # si (suelo ∪ basura) ocupa < 5 % de la foto, el % se calcula sobre la foto completa
UMBRAL_URGENTE = 20.0
CAMPOS = ["fecha", "lugar", "porcentaje", "comentario", "urgencia"]
PROMPT_CORTO = "Extrae el reporte de contaminación en JSON con las claves fecha, lugar, porcentaje, comentario y urgencia."
GEN_KW = dict(max_new_tokens=150, do_sample=False, temperature=None, top_p=None, top_k=None, repetition_penalty=1.0)

# ---------------- Visión ----------------
yolo = YOLO(str(RUTA_YOLO))
SEG_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
proc_seg = SegformerImageProcessor.from_pretrained(SEG_ID)
segformer = SegformerForSemanticSegmentation.from_pretrained(SEG_ID).eval().to(DEVICE)
NOMBRES_SUELO = {"floor", "road", "sidewalk", "grass", "earth", "field", "sand", "path", "dirt track", "land"}
IDS_SUELO = [i for i, n in segformer.config.id2label.items() if n.split(";")[0].strip() in NOMBRES_SUELO]


def mascara_basura(res):
    h, w = res.orig_shape
    if res.masks is None:
        return np.zeros((h, w), bool)
    m = res.masks.data.cpu().numpy().any(axis=0)
    if m.shape != (h, w):
        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return m


@torch.no_grad()
def mascara_suelo(img_pil):
    entrada = proc_seg(img_pil, return_tensors="pt").to(segformer.device)
    etiquetas = segformer(**entrada).logits.argmax(1)[0].cpu().numpy()
    suelo = np.isin(etiquetas, IDS_SUELO).astype(np.uint8)
    return cv2.resize(suelo, img_pil.size, interpolation=cv2.INTER_NEAREST).astype(bool)


def pintar(img, mascara, color, alpha=0.55):
    out = img.copy()
    out[mascara] = ((1 - alpha) * out[mascara] + alpha * np.array(color)).astype(np.uint8)
    return out


def analizar_imagen(img, conf=0.25):
    """Foto -> % de contaminación del suelo e imagen con las máscaras."""
    img_pil = ImageOps.exif_transpose(img).convert("RGB")
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    res = yolo.predict(img_bgr, imgsz=IMGSZ, conf=conf, retina_masks=False, verbose=False,
                       device="0" if DEVICE == "cuda" else "cpu")[0]
    basura, suelo = mascara_basura(res), mascara_suelo(img_pil)
    zona = suelo | basura
    pct = basura.sum() / zona.sum() * 100 if zona.mean() >= MIN_SUELO else basura.mean() * 100
    img_np = np.array(img_pil)
    overlay = pintar(pintar(img_np, suelo & ~basura, (0, 120, 255), 0.4), basura, (255, 0, 0), 0.6)
    return round(float(pct), 1), overlay


# ---------------- Lenguaje ----------------
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                            dtype=torch.float16 if DEVICE == "cuda" else torch.float32).to(DEVICE)
modelo = PeftModel.from_pretrained(base, str(RUTA_LORA)).eval()


def leer_json(texto):
    m = re.search(r"\{.*\}", texto, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return d if isinstance(d, dict) and all(c in d for c in CAMPOS) else None


def conversar(mensajes, max_new_tokens=200, adaptador=True):
    entrada = tok.apply_chat_template(mensajes, add_generation_prompt=True, tokenize=False)
    inputs = tok(entrada, return_tensors="pt").to(DEVICE)
    kw = {**GEN_KW, "max_new_tokens": max_new_tokens}
    with torch.no_grad():
        if adaptador:
            salida = modelo.generate(**inputs, **kw, pad_token_id=tok.pad_token_id)
        else:
            with modelo.disable_adapter():
                salida = modelo.generate(**inputs, **kw, pad_token_id=tok.pad_token_id)
    return tok.decode(salida[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def generar_ficha(texto, porcentaje):
    entrada = f"Mensaje ciudadano: {texto} | Visión: {porcentaje}% contaminación del suelo."
    resp = conversar([{"role": "system", "content": PROMPT_CORTO}, {"role": "user", "content": entrada}], 150)
    return leer_json(resp), resp


# ---------------- Historial e informe ----------------
HISTORIAL = []
os.makedirs(AQUI / "reportes_img", exist_ok=True)

PROMPT_RESUMEN = """Redacta un resumen ejecutivo formal en español (máximo 4 frases) para la autoridad que debe atender reportes ciudadanos de basura.
Usa SOLO los datos del JSON: no inventes cifras, lugares, fechas, causas ni recomendaciones.
Menciona cuántos reportes hay, cuántos son urgentes y los lugares con más contaminación.
No uses listas ni texto entre corchetes."""


def estadisticas(df):
    por_lugar = (df.groupby("Lugar")
                   .agg(reportes=("Lugar", "size"), urgentes=("Urgente", "sum"), promedio=("% contaminación", "mean"))
                   .sort_values(["urgentes", "promedio"], ascending=False))
    return {
        "total_reportes": int(len(df)),
        "reportes_urgentes": int(df["Urgente"].sum()),
        "contaminacion_promedio_pct": round(float(df["% contaminación"].mean()), 1),
        "contaminacion_maxima_pct": round(float(df["% contaminación"].max()), 1),
        "lugares": [{"lugar": l, "reportes": int(r.reportes), "urgentes": int(r.urgentes),
                     "promedio_pct": round(float(r.promedio), 1)} for l, r in por_lugar.head(5).iterrows()],
    }


def resumen_plantilla(est):
    lugares = "; ".join(f"{l['lugar']} ({l['reportes']} reporte(s), {l['urgentes']} urgente(s), "
                        f"{l['promedio_pct']}% de contaminación promedio)" for l in est["lugares"])
    return (f"Se recibieron {est['total_reportes']} reportes ciudadanos, de los cuales {est['reportes_urgentes']} "
            f"fueron clasificados como urgentes. La contaminación promedio del suelo fue de "
            f"{est['contaminacion_promedio_pct']}% (máximo {est['contaminacion_maxima_pct']}%). "
            f"Los puntos que requieren mayor atención son: {lugares}.")


def puntos_criticos(est):
    return "\n".join(f"- **{l['lugar']}**: {l['reportes']} reporte(s), {l['urgentes']} urgente(s), "
                     f"{l['promedio_pct']}% de contaminación promedio del suelo." for l in est["lugares"])


def revisar(texto, est):
    nums = lambda s: {float(n.replace(",", ".")) for n in re.findall(r"\d+(?:[.,]\d+)?", s)}
    avisos = []
    inventados = nums(texto) - nums(json.dumps(est, ensure_ascii=False))
    if inventados:
        avisos.append(f"cifras que no están en los datos: {sorted(inventados)}")
    if "[" in texto:
        avisos.append("texto entre corchetes sin rellenar")
    if not any(l["lugar"] in texto for l in est["lugares"]):
        avisos.append("no menciona ningún lugar de la lista")
    return avisos


def tabla_md(d):
    cab = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns) + "\n"
    return cab + "\n".join("| " + " | ".join(str(v) for v in fila) + " |" for fila in d.itertuples(index=False))


def generar_informe():
    if not HISTORIAL:
        return "Aún no hay reportes. Envía al menos uno."
    df = pd.DataFrame([{
        "Fecha": h["ficha"]["fecha"] or "no indicada", "Lugar": h["ficha"]["lugar"],
        "% contaminación": h["ficha"]["porcentaje"], "Urgente": bool(h["ficha"]["urgencia"]),
        "Comentario": h["ficha"]["comentario"], "Imagen": h["imagen"],
    } for h in HISTORIAL]).sort_values(["Urgente", "% contaminación"], ascending=False).reset_index(drop=True)
    df.index += 1
    tabla = df.drop(columns="Imagen")
    urgentes = tabla[tabla["Urgente"]]
    est = estadisticas(df)
    candidato = conversar([{"role": "system", "content": PROMPT_RESUMEN},
                           {"role": "user", "content": json.dumps(est, ensure_ascii=False)}], adaptador=False)
    avisos = revisar(candidato, est)
    if avisos:
        resumen, fuente = resumen_plantilla(est), "plantilla (el texto del LLM no pasó la revisión)"
    else:
        resumen, fuente, avisos = candidato, "LLM, revisado automáticamente", ["sin avisos"]
    informe = f"""# Informe de reportes ciudadanos sobre contaminación por basura

**Fecha de elaboración:** {date.today().isoformat()}
**Reportes procesados:** {len(df)}

## 1. Resumen ejecutivo
{resumen}

*Redacción: {fuente}. Revisión automática: {', '.join(avisos)}.*

## 2. Puntos críticos (dónde hay más contaminación)
{puntos_criticos(est)}

## 3. Reportes urgentes
{tabla_md(urgentes) if len(urgentes) else "No hubo reportes urgentes."}

## 4. Detalle de todos los reportes
{tabla_md(tabla)}

## 5. Nota
La urgencia y los porcentajes son estimaciones automáticas. Toda decisión debe ser validada por una persona antes de actuar.
"""
    df.to_csv(AQUI / "reportes_ciudadanos.csv", index_label="Prioridad")
    (AQUI / "informe_reportes.md").write_text(informe, encoding="utf-8")
    return informe


# ---------------- Interfaz ----------------
def procesar_reporte(imagen, texto):
    if imagen is None or not texto.strip():
        return {"error": "Sube una foto y escribe la queja."}, None
    porcentaje, overlay = analizar_imagen(imagen)
    ficha, cruda = generar_ficha(texto, porcentaje)
    if ficha is None:
        return {"respuesta_cruda": cruda}, overlay
    ruta = AQUI / "reportes_img" / f"demo_{len(HISTORIAL) + 1}.png"
    Image.fromarray(overlay).save(ruta)
    HISTORIAL.append({"ficha": ficha, "imagen": str(ruta)})
    return ficha, overlay


with gr.Blocks(title="Reportes ciudadanos de basura") as demo:
    gr.Markdown("# Prototipo: reportes ciudadanos de contaminación por basura\n"
                "Visión (YOLOv8n-seg + SegFormer) → Lenguaje (Qwen2.5-0.5B + LoRA) → Informe. "
                "Una persona debe validar cada reporte antes de actuar.")
    with gr.Row():
        with gr.Column():
            foto = gr.Image(type="pil", label="Foto de la basura")
            queja = gr.Textbox(label="Queja del ciudadano", lines=3,
                               placeholder="Ej: ¡Qué asco! En la Calle Madero hay basura tapando el drenaje desde ayer.")
            enviar = gr.Button("Procesar reporte", variant="primary")
        with gr.Column():
            ficha_out = gr.JSON(label="Ficha extraída (JSON)")
            img_out = gr.Image(label="Visión: basura (rojo) y suelo (azul)")
    enviar.click(procesar_reporte, [foto, queja], [ficha_out, img_out])
    gr.Markdown("## Informe con los reportes acumulados")
    boton_informe = gr.Button("Generar informe")
    informe_out = gr.Markdown()
    boton_informe.click(generar_informe, None, informe_out)

if __name__ == "__main__":
    demo.launch(inbrowser=True)
