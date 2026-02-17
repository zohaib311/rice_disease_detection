### **First Step.**

_First of All we have to train rice detector that will detect that this image is rice leaf image or not. if this is an rice leaf image then go to the nect step. if not then show message._

#### Involved things:

- Trained model by giving rice and non rice images
- Trained model name saved by `.h5` entention.

#### Second step.

- Firstly we splits dataset according to its category dataset.
- Then train model to train `.h5` model by using that dataset that was splited using`splite_dataset.py`.
- Then evaluate model to evealutae the trained model to test images correctly.
- And lastly `app.py` to rum application using `Flask App`.

  **During Second step if any file other then `PNG JPG` was uploaded then an message show to the user to upload correct form of image. and then analyes that image to predict result.**

---

#### ==> Rice Disease Detection Project - Sharing and Setup Guide

```
rice_disease_detection/
│
├── app.py                    # Flask app
├── train_model.py            # Disease model training
├── evaluate_model.py         # Model evaluation
├── train_rice_detector.py    # Rice vs Not-Rice training
│
├── model/                     # Folder with saved models
│   ├── rice_model.h5          # Trained disease model
│   └── rice_detector.h5       # Trained rice detector model
│
├── dataset/                   # Optional: Small sample dataset for testing
│   ├── train/
│   ├── val/
│   └── test/
│
├── rice_vs_not_rice/          # Optional: For training the gate model
│
├── templates/                 # Flask HTML templates
│   └── index.html
│
├── static/                     # Uploaded images folder
│   └── uploads/
│
├── requirements.txt           # List of dependencies
├── README.md                   # Instructions
└── .gitignore                  # Ignore unnecessary files
```

##### **Must Include**

- `model/` folder → So others don’t need to retrain the models.
- `requirements.txt` → So they can install exact dependencies.
- `app.py` and HTML templates (`templates/`).

##### Do NOT Include

- `venv/` folder (virtual environment).
- Large datasets (unless necessary for testing).
- Cache or temp files like `__pycache__/`.

---

#### **. Generate requirements.txt**

Inside your **virtual environment**, run:

```
pip freeze > requirements.txt
```

This generates a file listing all installed libraries, for example:

```
Flask==2.3.2
tensorflow==2.16.1
numpy==1.26.4
Pillow==10.2.0
matplotlib==3.9.0
scikit-learn==1.5.0
```

---

#### **. Zip the Project Folder**

```bash
zip -r rice_disease_detection.zip rice_disease_detection/
```

Then upload or send the zip file.

---

#### **. Steps for the Other Person to Run It**

Provide these instructions so others can set up and run your project.

##### **Step A: Unzip the Project**

```bash
unzip rice_disease_detection.zip
cd rice_disease_detection
```

##### **Step B: Create a Virtual Environment**

```bash
python -m venv venv
```

**Activate it:**

- **Windows:**

  ```bash
  venv\Scripts\activate
  ```

- **Mac/Linux:**
  ```bash
  source venv/bin/activate
  ```

---

##### **Step C: Install Requirements**

Install all dependencies:

```bash
pip install -r requirements.txt
```

✅ This ensures the exact same versions of libraries are installed.

---

#### **Step D: Run the Flask App**

```bash
python app.py
```

Then open your browser and go to:

```
http://127.0.0.1:5000/
```

---

##### How to Delete old virtual environment (IMPORTANT)

## Go to your project folder and delete:

```
venv
```

# Or Run

```bash
rmdir /s /q venv

```
