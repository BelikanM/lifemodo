# === LifeModo Multimodal Training Pipeline (Streamlit Version) ===

import os
import time
import json
import gc
import shutil
import fitz
import pytesseract
import cv2
import streamlit as st
from ultralytics import YOLO
import tensorflow as tf
import speech_recognition as sr  # For audio processing
from gtts import gTTS  # For text-to-speech, if needed
import whisper  # For advanced audio transcription

# Disable GPU for TensorFlow to avoid compatibility issues
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
tf.config.set_visible_devices([], 'GPU')

# === CONFIGURATION ===
BASE_DIR = os.path.expanduser("~/lifemodo")  # Change selon ton chemin
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
IMAGES_DIR = os.path.join(DATASET_DIR, "images/train")
LABELS_DIR = os.path.join(DATASET_DIR, "labels/train")
TEXT_DIR = os.path.join(DATASET_DIR, "text")
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
EXPORT_DIR = os.path.join(BASE_DIR, "exported_models")
STATUS_FILE = os.path.join(BASE_DIR, "status.json")

for d in [IMAGES_DIR, LABELS_DIR, TEXT_DIR, AUDIO_DIR, EXPORT_DIR]:
    os.makedirs(d, exist_ok=True)

if os.path.exists(STATUS_FILE):
    with open(STATUS_FILE, "r") as f:
        status = json.load(f)
    # Migrate old key if present for backward compatibility
    if "processed_pdfs" in status and "processed_files" not in status:
        status["processed_files"] = status.pop("processed_pdfs")
        with open(STATUS_FILE, "w") as f:
            json.dump(status, f)
else:
    status = {"processed_files": []}
    with open(STATUS_FILE, "w") as f:
        json.dump(status, f)

# === LOG STREAMLIT ===
def log(msg):
    st.info(f"[{time.strftime('%H:%M:%S')}] {msg}")

# === IMPROVED UI DESIGN ===
st.set_page_config(page_title="LifeModo Multimodal Training", layout="wide")
st.title("🛠️ LifeModo Multimodal Training Pipeline")
st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    st.header("⚙️ Paramètres")
    PREVIEW_IMAGES = st.checkbox("Prévisualiser les images OCR", value=False, key="preview")
    total_epochs = st.slider("Nombre d'époques YOLO", min_value=1, max_value=200, value=50, key="epochs")
    train_text = st.checkbox("Entraîner sur le texte extrait", value=True)
    train_audio = st.checkbox("Entraîner sur l'audio (si disponible)", value=True)
    export_button = st.button("Exporter les modèles", key="export_btn")

with col2:
    st.header("📊 Statut")
    st.json(status)

# === OCR ===
def generate_annotations_with_ocr(image_path, label_output_path):
    image = cv2.imread(image_path)
    if image is None:
        log(f"Image corrompue ignorée : {image_path}")
        return False

    h, w, _ = image.shape
    try:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    except Exception as e:
        log(f"Erreur OCR sur {image_path} : {e}")
        return False

    found = False
    for i in range(len(data['text'])):
        text = data['text'][i].strip()
        if not text:
            continue
        x, y, bw, bh = data['left'][i], data['top'][i], data['width'][i], data['height'][i]
        x_center = (x + bw / 2) / w
        y_center = (y + bh / 2) / h
        bw_norm, bh_norm = bw / w, bh / h
        with open(label_output_path, "a") as label_file:
            label_file.write(f"0 {x_center:.6f} {y_center:.6f} {bw_norm:.6f} {bh_norm:.6f}\n")
        found = True
        if PREVIEW_IMAGES:
            cv2.rectangle(image, (x, y), (x + bw, y + bh), (0, 255, 0), 2)

    if found and PREVIEW_IMAGES:
        st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=os.path.basename(image_path))

    log(f"Annotations OCR générées pour : {image_path} - Trouvé : {found}")
    return found

# === TEXT EXTRACTION ===
def extract_text_from_pdf(pdf_path, text_output_path):
    pdf = fitz.open(pdf_path)
    text = ""
    for page in pdf:
        text += page.get_text()
    with open(text_output_path, "w") as f:
        f.write(text)
    log(f"Texte extrait pour : {pdf_path}")
    pdf.close()

# === AUDIO PROCESSING (Assuming audio files uploaded separately or extracted) ===
def process_audio(audio_path, text_output_path):
    try:
        model = whisper.load_model("base")
        result = model.transcribe(audio_path)
        with open(text_output_path, "w") as f:
            f.write(result["text"])
        log(f"Audio transcrit pour : {audio_path}")
    except Exception as e:
        log(f"Erreur transcription audio : {e}")

# === EXTRACTION PDF ===
def extract_from_pdf(pdf_path, pdf_name):
    if pdf_name in status["processed_files"]:
        log(f"{pdf_name} déjà traité.")
        return

    log(f"Début extraction PDF : {pdf_name}")
    pdf = fitz.open(pdf_path)
    total_images = sum(len(pdf[page].get_images(full=True)) for page in range(len(pdf)))
    progress_bar = st.progress(0)
    processed = 0

    text_output_path = os.path.join(TEXT_DIR, f"{pdf_name}.txt")
    extract_text_from_pdf(pdf_path, text_output_path)

    for page_num in range(len(pdf)):
        page = pdf[page_num]
        images = page.get_images(full=True)
        for img_index, img in enumerate(images):
            xref = img[0]
            base_image = pdf.extract_image(xref)
            image_bytes = base_image["image"]
            image_filename = f"{pdf_name}_page{page_num+1}_{img_index}.png"
            full_image_path = os.path.join(IMAGES_DIR, image_filename)

            if not os.path.exists(full_image_path):
                with open(full_image_path, "wb") as img_file:
                    img_file.write(image_bytes)

                label_output_path = os.path.join(LABELS_DIR, f"{pdf_name}_page{page_num+1}_{img_index}.txt")
                generate_annotations_with_ocr(full_image_path, label_output_path)

            processed += 1
            progress_bar.progress(processed / max(total_images, 1))

    pdf.close()
    status["processed_files"].append(pdf_name)
    with open(STATUS_FILE, "w") as f:
        json.dump(status, f)
    log(f"Extraction terminée pour : {pdf_name}")

# === ENTRAÎNEMENT YOLO (Visual) per PDF ===
def train_yolo(pdf_name, total_epochs=50):
    yaml_path = os.path.join(BASE_DIR, f"data_{pdf_name}.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"""
path: {BASE_DIR}/dataset
train: images/train
val: images/train
nc: 1
names: ['texte']
""")

    model_dir = os.path.join(BASE_DIR, f"{pdf_name}_model")
    weights_dir = os.path.join(model_dir, "weights")
    last_checkpoint = os.path.join(weights_dir, "last.pt")
    os.makedirs(weights_dir, exist_ok=True)

    if os.path.exists(last_checkpoint):
        model = YOLO(last_checkpoint)
        log("Checkpoint trouvé. Reprise de l'entraînement.")
        resume = True
    else:
        model = YOLO('yolov8n.pt')
        log("Aucun checkpoint trouvé. Démarrage depuis zéro.")
        resume = False

    start_time = time.time()
    model.train(
        data=yaml_path,
        epochs=total_epochs,
        imgsz=640,
        project=BASE_DIR,
        name=f"{pdf_name}_model",
        batch=16,
        resume=resume
    )
    elapsed = time.time() - start_time
    log(f"Entraînement YOLO pour {pdf_name} terminé en {elapsed/60:.2f} minutes.")
    return model

# === ENTRAÎNEMENT TEXTE (Simple example with TF for text classification or embedding) ===
def train_text_model(pdf_name):
    text_path = os.path.join(TEXT_DIR, f"{pdf_name}.txt")
    if not os.path.exists(text_path):
        log(f"Aucun texte pour {pdf_name}")
        return

    # Example: Simple text model (expand as needed, e.g., for NLP tasks)
    with open(text_path, "r") as f:
        text = f.read()

    # Placeholder for text training (e.g., fine-tune BERT or simple embedding)
    log(f"Entraînement texte pour {pdf_name} (placeholder) terminé.")

# === ENTRAÎNEMENT AUDIO ===
def train_audio_model(pdf_name, audio_path=None):
    if audio_path is None:
        log("Aucun audio fourni.")
        return

    text_output_path = os.path.join(TEXT_DIR, f"{pdf_name}_audio.txt")
    process_audio(audio_path, text_output_path)
    # Placeholder for audio model training (e.g., speech recognition fine-tuning)
    log(f"Entraînement audio pour {pdf_name} (placeholder) terminé.")

# === EXPORT MODELES ===
def export_model_formats(model, pdf_name):
    model_path = os.path.join(BASE_DIR, f"{pdf_name}_model/weights/best.pt")
    if model is None:
        model = YOLO(model_path)

    log(f"Export des modèles pour {pdf_name} en cours...")
    onnx_default = model.export(format="onnx")
    onnx_target = os.path.join(EXPORT_DIR, f"{pdf_name}.onnx")
    shutil.move(onnx_default, onnx_target)

    saved_default = model.export(format="saved_model")
    saved_target = os.path.join(EXPORT_DIR, f"{pdf_name}_tf")
    shutil.move(saved_default, saved_target)

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_target)
    tflite_model = converter.convert()
    with open(os.path.join(EXPORT_DIR, f"{pdf_name}.tflite"), "wb") as f:
        f.write(tflite_model)

    # Conversion TF.js
    log(f"Conversion en TensorFlow.js pour {pdf_name}...")
    os.system("pip install -q tensorflowjs")
    tfjs_dir = os.path.join(EXPORT_DIR, f"{pdf_name}_tfjs")
    if os.path.exists(tfjs_dir):
        shutil.rmtree(tfjs_dir)
    os.makedirs(tfjs_dir, exist_ok=True)
    os.system(f"tensorflowjs_converter --input_format=tf_saved_model {saved_target} {tfjs_dir}")
    log(f"=== Exports pour {pdf_name} terminés ===")

# === TELEVERSEMENT FICHIERS ===
st.header("📤 Téléversez vos fichiers")
uploaded_pdfs = st.file_uploader("Téléversez vos PDFs", type=["pdf"], accept_multiple_files=True)
uploaded_audios = st.file_uploader("Téléversez vos Audios (optionnel)", type=["wav", "mp3"], accept_multiple_files=True)

if uploaded_pdfs:
    for uploaded_pdf in uploaded_pdfs:
        pdf_path = os.path.join(BASE_DIR, uploaded_pdf.name)
        pdf_name = os.path.splitext(uploaded_pdf.name)[0]
        with open(pdf_path, "wb") as f:
            f.write(uploaded_pdf.read())
        extract_from_pdf(pdf_path, pdf_name)

if uploaded_audios:
    for uploaded_audio in uploaded_audios:
        audio_path = os.path.join(AUDIO_DIR, uploaded_audio.name)
        pdf_name = os.path.splitext(uploaded_audio.name)[0]  # Assuming audio named after PDF
        with open(audio_path, "wb") as f:
            f.write(uploaded_audio.read())

# === ENTRAINEMENT MANUEL ===
if st.button("🏋️ Entraîner Modèles"):
    for pdf_name in status["processed_files"]:
        model = train_yolo(pdf_name, total_epochs)
        if train_text:
            train_text_model(pdf_name)
        if train_audio:
            audio_path = os.path.join(AUDIO_DIR, f"{pdf_name}.wav")  # Example, adjust extension
            if os.path.exists(audio_path):
                train_audio_model(pdf_name, audio_path)
        export_model_formats(model, pdf_name)

# === EXPORT MANUEL ===
if export_button:
    for pdf_name in status["processed_files"]:
        export_model_formats(None, pdf_name)
    st.success("✅ Export terminé pour tous les modèles.")