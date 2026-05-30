from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import json
import os

app = Flask(__name__)

# Load trained model
model = tf.keras.models.load_model(
    "model/best_model.keras"
)

# Load class names
with open("model/class_names.json", "r") as f:
    class_names = json.load(f)

# Monument descriptions
descriptions = {

    "TajMahal":
    "The Taj Mahal is a white marble mausoleum located in Agra, India.",

    "IndiaGate":
    "India Gate is a war memorial located in New Delhi.",

    "QutubMinar":
    "Qutub Minar is a UNESCO World Heritage Site located in Delhi."

}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['image']

    filepath = os.path.join(
        "static",
        file.filename
    )

    file.save(filepath)

    # Load image
    img = image.load_img(
        filepath,
        target_size=(224, 224)
    )

    img_array = image.img_to_array(img)

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    img_array = img_array / 255.0

    # Predict
    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    predicted_class = class_names[predicted_index]

    confidence = round(
        np.max(prediction) * 100,
        2
    )

    description = descriptions.get(
        predicted_class,
        "No description available."
    )

    return render_template(
        'result.html',
        prediction=predicted_class,
        confidence=confidence,
        description=description,
        image_path=filepath
    )

if __name__ == '__main__':
    app.run(debug=True)