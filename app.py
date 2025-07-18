from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

app = Flask(__name__)

# Load trained model
MODEL_PATH = 'model/rice_model.h5'
model = load_model(MODEL_PATH)

# Class names (same order as training)
CLASS_NAMES = ['Bacterial leaf blight', 'Brown spot', 'Leaf smut']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return "No image uploaded."

    file = request.files['image']

    if file.filename == '':
        return "No selected file."

    # Save uploaded image
    file_path = os.path.join('static', file.filename)
    file.save(file_path)

    # Preprocess the image
    img = Image.open(file_path).resize((224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    prediction = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(prediction)]

    return render_template('index.html',
                           prediction=predicted_class,
                           image_path=file_path)

if __name__ == '__main__':
    app.run(debug=True)
