# AI Monument Recognition System

## Overview

AI Monument Recognition System is a Deep Learning project that identifies famous monuments from uploaded images. The project uses TensorFlow, MobileNetV2, and Flask to classify monument images and display prediction results through a web interface.

## Features

* Upload monument images through a web interface
* AI-based monument recognition
* Supports multiple monument classes
* Deep Learning model using MobileNetV2
* Flask-powered web application
* Image preprocessing and prediction pipeline

## Technologies Used

* Python
* TensorFlow / Keras
* MobileNetV2
* Flask
* NumPy
* Pillow

## Project Structure

MonumentRecognition/

├── app.py

├── train_model.py

├── requirements.txt

├── README.md

├── static/

├── templates/

├── dataset/ (not uploaded to GitHub)

└── model/ (not uploaded to GitHub)

## Installation

1. Clone the repository:

git clone https://github.com/your-username/MonumentRecognitionAI.git

2. Navigate to the project folder:

cd MonumentRecognitionAI

3. Install dependencies:

pip install -r requirements.txt

## Training the Model

Run:

python train_model.py

The trained model will be saved inside the model folder.

## Running the Application

Run:

python app.py

Open your browser and visit:

http://127.0.0.1:5000

## Model Performance

* Number of Classes: 24
* Validation Accuracy: Approximately 80%

## Future Enhancements

* More monument classes
* Webcam prediction
* Confidence visualization
* Monument information retrieval
* Cloud deployment

## License

This project is intended for educational and learning purposes.
