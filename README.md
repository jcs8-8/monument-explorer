# monument-explorer

# Heritage Atlas

**Heritage Atlas** is an AI-powered web app that identifies Indian monuments from photographs. Upload an image, and a fine-tuned **MobileNetV2** model predicts the landmark, shows a confidence score, suggests alternate matches, and displays a short historical description.

Built with **TensorFlow/Keras** for training and **Flask** for the interface.

---

## Table of contents

- [Features](#features)
- [Demo](#demo)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Dataset setup](#dataset-setup)
- [Training the model](#training-the-model)
- [Running the web app](#running-the-web-app)
- [Supported monuments](#supported-monuments)
- [How it works](#how-it-works)
- [Troubleshooting](#troubleshooting)
- [Tips for better accuracy](#tips-for-better-accuracy)
- [License](#license)

---

## Features

### Web application
- Drag-and-drop or click-to-upload image interface
- Live preview before prediction
- Loading state while the model runs
- Results page with confidence ring, location, and description
- Runner-up predictions when confidence is split across classes
- Low-confidence warning for uncertain uploads
- Responsive layout for mobile and desktop

### Machine learning
- Transfer learning with **MobileNetV2** (ImageNet weights)
- Data augmentation (rotation, zoom, shear, flip, brightness)
- 80/20 train–validation split from folder structure
- **Early stopping** and **ModelCheckpoint** (best validation accuracy)
- Up to **24 monument classes** from the dataset

---

## Demo

1. Start the app: `python app.py`
2. Open [http://127.0.0.1:5000](http://127.0.0.1:5000)
3. Upload a clear photo of a monument
4. View the predicted name, location, confidence, and alternatives

---

## Tech stack

| Layer | Technology |
|-------|------------|
| Deep learning | TensorFlow 2.x, Keras |
| Model | MobileNetV2 + GlobalAveragePooling + Dense head |
| Backend | Flask |
| Image I/O | Pillow, NumPy, SciPy |
| Frontend | HTML, CSS, vanilla JavaScript |
| Fonts | Fraunces, DM Sans (Google Fonts) |

---

## Project structure

```
MonumentRecognition/
├── app.py                 # Flask server and prediction API
├── train_model.py         # Dataset loading, training, and model export
├── README.md
├── .gitignore
│
├── dataset/               # Training images (not in Git — add locally)
│   ├── tajmahal          Agra, Uttar_Pradesh/
│   ├── qutub_minar       Delhi/
│   └── ...                # One folder per class
│
├── model/                 # Trained weights (not in Git — train locally)
│   ├── best_model.keras   # Used by the web app
│   ├── monument_model.keras
│   └── class_names.json
│
├── static/
│   ├── css/
│   │   └── app.css        # Shared styles
│   └── uploads/           # User uploads (created at runtime)
│
└── templates/
    ├── base.html          # Layout shell
    ├── index.html         # Upload page
    └── result.html        # Prediction results
```

---

## Prerequisites

- **Python 3.10+** (3.11 recommended)
- **pip**
- A local copy of the **dataset** (see below)
- Enough disk space for TensorFlow and model files (~2 GB+)

> **Windows note:** TensorFlow 2.11+ does not use the GPU on native Windows. Training and inference run on **CPU**. For GPU training, use WSL2 or Linux.

---

## Installation

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd MonumentRecognition
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

There is no `requirements.txt` in the repo yet. Install packages manually:

```bash
pip install tensorflow flask pillow numpy scipy werkzeug
```

| Package | Purpose |
|---------|---------|
| `tensorflow` | Model training and inference |
| `flask` | Web server |
| `pillow` | Image loading for Keras |
| `numpy` | Array operations |
| `scipy` | Augmentation utilities used by Keras |
| `werkzeug` | Secure file handling |

---

## Dataset setup

Training expects images organized **one folder per monument class**:

```
dataset/
├── tajmahal          Agra, Uttar_Pradesh/
│   ├── img001.jpg
│   └── ...
├── India_gate           Delhi/
└── ...
```

**Rules:**
- Folder name = class label (name and location can be separated by multiple spaces).
- Supported image formats: `.jpg`, `.jpeg`, `.png`
- Aim for **balanced** classes (similar image counts per folder).
- Remove duplicate or junk folders (e.g. `alai_darwaza      Delhi - Copy`) before training to avoid confusing the model.

The repository **does not include** `dataset/` (see `.gitignore`). Add your own images locally.

**Approximate split used by `train_model.py`:**
- ~80% training (848 images in a typical run)
- ~20% validation (206 images)

---

## Training the model

From the project root:

```bash
python train_model.py
```

**What happens:**
1. Loads images from `dataset/` with augmentation
2. Saves `model/class_names.json`
3. Downloads MobileNetV2 ImageNet weights on first run
4. Trains for up to **30 epochs** with early stopping (patience 5)
5. Saves the best checkpoint to `model/best_model.keras`
6. Saves the final weights to `model/monument_model.keras`
7. Prints validation accuracy at the end

**Training time:** Depends on CPU/GPU and dataset size. On CPU, expect **tens of minutes to a few hours**.

The web app loads **`model/best_model.keras`**. Retrain or replace that file to update predictions.

---

## Running the web app

Ensure `model/best_model.keras` and `model/class_names.json` exist (train first or copy pre-trained files).

```bash
python app.py
```

Open in your browser:

```
http://127.0.0.1:5000
```

**Accepted upload formats:** JPG, JPEG, PNG, WEBP

Uploads are stored under `static/uploads/` with random filenames.

To stop the server, press `Ctrl+C` in the terminal.

---

## Supported monuments

The model is trained on **24 classes** from the dataset. Examples include:

| Monument | Region (from labels) |
|----------|----------------------|
| Taj Mahal | Agra, Uttar Pradesh |
| India Gate | Delhi |
| Qutub Minar | Delhi |
| Golden Temple | Amritsar, Punjab |
| Charminar | Hyderabad, Telangana |
| Gateway of India | Mumbai, Maharashtra |
| Hawa Mahal | Jaipur, Rajasthan |
| Mysore Palace | Mysore, Karnataka |
| Lotus Temple | Delhi |
| Humayun's Tomb | Delhi |
| Fatehpur Sikri | Agra, Uttar Pradesh |
| Khajuraho | Madhya Pradesh |
| Ellora Caves | Verul, Maharashtra |
| Sun Temple Konark | Odisha |
| Victoria Memorial | Kolkata, West Bengal |
| Basilica of Bom Jesus | Goa |
| Thanjavur Temple | Tamil Nadu |
| … and more Delhi / regional sites |

Exact class names are stored in `model/class_names.json` after training.

---

## How it works

```
┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
│ User upload │ ──► │ Resize 224×224│ ──► │ MobileNetV2 CNN │
│  (Flask)    │     │  Normalize    │     │  + classifier   │
└─────────────┘     └──────────────┘     └────────┬────────┘
                                                  │
                     ┌────────────────────────────▼────────────────────────────┐
                     │ Softmax → top class + confidence + alternate predictions │
                     └────────────────────────────┬────────────────────────────┘
                                                  │
                     ┌────────────────────────────▼────────────────────────────┐
                     │ Parse label → name + location → description → result UI │
                     └─────────────────────────────────────────────────────────┘
```

**Training pipeline (`train_model.py`):**
- Base: MobileNetV2 (no top), fine-tuned
- Head: GlobalAveragePooling2D → Dense(256, relu) → Dropout(0.5) → Dense(num_classes, softmax)
- Optimizer: Adam (learning rate `0.0001`)
- Loss: categorical crossentropy

**Inference (`app.py`):**
- Loads `best_model.keras` once at startup
- Predicts in a single forward pass
- Formats output for the Heritage Atlas result page

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: No module named 'tensorflow'` | Run `pip install tensorflow` |
| `Could not import PIL.Image` | Run `pip install pillow` |
| `This requires the scipy module` | Run `pip install scipy` |
| `OSError: No file or directory found: model/best_model.keras` | Run `python train_model.py` first |
| `Found 0 images belonging to X classes` | Check `dataset/` path and folder structure |
| App is slow on first prediction | TensorFlow warms up on first run; later requests are faster |
| Low accuracy on uploads | Use a clear, centered photo; retrain with more images per class |
| GPU not used on Windows | Expected for TensorFlow ≥ 2.11; use CPU or WSL2 |

---

## Tips for better accuracy

1. **Remove duplicate class folders** in `dataset/` before training.
2. Add more images per monument, especially underrepresented classes.
3. Use photos where the monument fills most of the frame.
4. Avoid heavy filters or extreme crops at upload time.
5. Retrain after changing the dataset; restart `app.py` to load the new `best_model.keras`.

---

## Future ideas

- Add `requirements.txt` and pin dependency versions
- Expand monument catalog and descriptions
- Webcam / live camera input
- Top-5 predictions on the results page
- Export model to TensorFlow Lite for mobile
- Deploy with Gunicorn + Docker

---

## License

This project is for **educational and learning purposes**. Use and modify it freely for study and personal projects.

---

**Heritage Atlas** — Explore India's monuments through computer vision.
