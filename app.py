from flask import Flask, render_template, request, flash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

app = Flask(__name__)
app.secret_key = "secretkey"  # Required for flashing messages

# Load trained models
DISEASE_MODEL_PATH = 'model/rice_model.h5'
GATE_MODEL_PATH = 'model/rice_detector.h5'

disease_model = load_model(DISEASE_MODEL_PATH)
rice_gate_model = load_model(GATE_MODEL_PATH)

# Dynamically load class names from dataset structure
DATASET_DIR = "dataset/train"
CLASS_NAMES = sorted(os.listdir(DATASET_DIR))
print(f"Loaded Class Names: {CLASS_NAMES}")

# Allowed file extensions
ALLOWED_EXT = {'png', 'jpg', 'jpeg'}

# Thresholds
RICE_GATE_THRESHOLD = 0.50     # Probability from rice gate model
DISEASE_THRESHOLD = 0.60       # Max probability from disease model

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        flash("❌ No file uploaded. Please upload an image file.")
        return render_template('index.html')

    file = request.files['image']

    if file.filename == '':
        flash("❌ No file selected. Please choose an image file.")
        return render_template('index.html')

    if not allowed_file(file.filename):
        flash("❌ Invalid file type! Please upload a JPG or PNG image.")
        return render_template('index.html')

    # Check if file is a real image
    try:
        img = Image.open(file)
        img.verify()  # Verify image integrity
        file.seek(0)
    except Exception:
        flash("❌ The uploaded file is not a valid image.")
        return render_template('index.html')

    # Ensure uploads folder exists
    upload_folder = 'static/uploads'
    os.makedirs(upload_folder, exist_ok=True)

    # Save uploaded image
    file_path = os.path.join(upload_folder, file.filename)
    file.save(file_path)

    # Preprocess the image for both models
    img = Image.open(file_path).convert("RGB").resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Step 1: Check with rice-vs-not-rice gate
    rice_prob = float(rice_gate_model.predict(img_array)[0][0])
    if rice_prob < RICE_GATE_THRESHOLD:
        flash("⚠️ This is not a rice plant image.")
        return render_template('index.html', image_path=file_path)

    # Step 2: Predict disease
    prediction = disease_model.predict(img_array)[0]
    max_prob = float(np.max(prediction))
    predicted_class = CLASS_NAMES[np.argmax(prediction)]

    if max_prob < DISEASE_THRESHOLD:
        flash("⚠️ This is not a rice plant image or disease not recognized.")
        return render_template('index.html', image_path=file_path)

    # If passes both checks, show prediction
    return render_template(
        'index.html',
        prediction=f"{predicted_class} ({max_prob*100:.2f}% confidence)",
        image_path=file_path
    )

if __name__ == '__main__':
    app.run(debug=True)
