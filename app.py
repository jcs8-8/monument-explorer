from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os
import re
import uuid
from werkzeug.utils import secure_filename

app = Flask(__name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}

# Load trained model
model = tf.keras.models.load_model("model/best_model.keras")

with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

MONUMENT_INFO = {
    "tajmahal": "The Taj Mahal is an ivory-white marble mausoleum on the Yamuna's right bank in Agra, built by Shah Jahan in memory of Mumtaz Mahal.",
    "india_gate": "India Gate is a war memorial arch on Rajpath in New Delhi, honoring soldiers who died in World War I and the Third Anglo-Afghan War.",
    "qutub_minar": "Qutub Minar is a 73-metre tapering tower of red sandstone and marble in Delhi, part of the Qutub complex and a UNESCO World Heritage Site.",
    "golden temple": "The Golden Temple (Harmandir Sahib) is the holiest Gurdwara of Sikhism, set in the Amrit Sarovar in Amritsar, Punjab.",
    "charminar": "Charminar is a mosque and monument with four grand arches and minarets, built in 1591 at the heart of Hyderabad.",
    "gateway of india": "The Gateway of India is an arch-monument on Mumbai's waterfront, built to commemorate the 1911 royal visit of King George V.",
    "hawa mahal": "Hawa Mahal is a five-storey palace of red and pink sandstone in Jaipur, famous for its honeycomb lattice of 953 windows.",
    "mysore_palace": "Mysore Palace is the official residence of the Wadiyar dynasty, blending Hindu, Muslim, Rajput, and Gothic styles in Karnataka.",
    "lotus_temple": "The Lotus Temple is a Bahá'í House of Worship in Delhi, shaped like a blooming lotus with 27 free-standing marble petals.",
    "humayun": "Humayun's Tomb in Delhi is a Mughal garden tomb that inspired the Taj Mahal and was among India's first major garden-tombs.",
    "fatehpur": "Fatehpur Sikri is a fortified city near Agra, briefly the Mughal capital under Akbar, known for Buland Darwaza and Jama Masjid.",
    "khajuraho": "The Khajuraho Group of Monuments are Hindu and Jain temples in Madhya Pradesh, renowned for nagara-style architecture and sculpture.",
    "ellora": "The Ellora Caves are rock-cut temples and monasteries near Aurangabad, representing Buddhist, Hindu, and Jain traditions.",
    "konark": "The Sun Temple at Konark is a 13th-century chariot-shaped temple dedicated to Surya, a UNESCO site on Odisha's coast.",
    "victoria": "The Victoria Memorial is a large marble building in Kolkata, dedicated to Queen Victoria and now a museum of Indian history.",
    "basilica": "Basilica of Bom Jesus in Old Goa holds the mortal remains of St. Francis Xavier and is a landmark of Baroque Portuguese architecture.",
    "tanjavur": "The Brihadeeswarar Temple at Thanjavur is a Chola-era granite temple and UNESCO site, celebrated for its vimana and Nandi statue.",
}


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def parse_class_label(raw_label):
    """Split dataset folder names into display name and location."""
    parts = re.split(r"\s{2,}", raw_label.strip())
    if len(parts) >= 2:
        name = parts[0].strip().replace("_", " ")
        location = parts[-1].strip().replace("_", " ")
        return name, location
    return raw_label.strip().replace("_", " "), ""


def lookup_description(name, location):
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    for hint, text in MONUMENT_INFO.items():
        if hint.replace(" ", "") in key or key in hint.replace(" ", ""):
            return text
    if location:
        return f"A historic monument and landmark located in {location}, recognized as part of India's rich architectural heritage."
    return "A recognized Indian monument identified from your photograph using our trained classification model."


def get_top_predictions(probs, limit=3):
    indices = np.argsort(probs)[::-1][:limit]
    results = []
    for idx in indices:
        name, location = parse_class_label(class_names[idx])
        results.append({
            "name": name,
            "location": location,
            "confidence": round(float(probs[idx]) * 100, 1),
        })
    return results


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index.html"), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return render_template("index.html"), 400

    if not allowed_file(file.filename):
        return render_template("index.html"), 400

    ext = file.filename.rsplit(".", 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join("static", "uploads", filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array, verbose=0)[0]
    predicted_index = int(np.argmax(prediction))
    predicted_class = class_names[predicted_index]

    monument_name, location = parse_class_label(predicted_class)
    confidence = round(float(np.max(prediction)) * 100, 1)
    description = lookup_description(monument_name, location)

    top = get_top_predictions(prediction)
    alternatives = [a for a in top[1:] if a["confidence"] >= 5]

    return render_template(
        "result.html",
        monument_name=monument_name,
        location=location,
        confidence=confidence,
        description=description,
        alternatives=alternatives,
        image_path=filepath.replace("\\", "/"),
    )


if __name__ == "__main__":
    app.run(debug=True)
