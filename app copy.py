from flask import Flask, render_template, request, flash
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

app = Flask(__name__)
app.secret_key = "secretkey"  # Required for flashing messages

# Load trained model
DISEASE_MODEL_PATH = 'model/rice_model.h5'
disease_model = load_model(DISEASE_MODEL_PATH)
GATE_MODEL_PATH = 'model/rice_detector.h5'
rice_gate_model = load_model(GATE_MODEL_PATH)

# Class names (same order as training)
CLASS_NAMES = ['Bacterial leaf blight', 'Brown spot', 'Leaf smut']

# Allowed file extensions
ALLOWED_EXT = {'png', 'jpg', 'jpeg'}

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

    # Preprocess the image
    img = Image.open(file_path).resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    prediction = disease_model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]

    # Show prediction with green background
    return render_template(
        'index.html',
        prediction=predicted_class,
        image_path=file_path
    )

if __name__ == '__main__':
    app.run(debug=True)
