import os
from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from werkzeug.utils import secure_filename

# =======================================================
# 1. CONFIGURATION
# =======================================================
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'ppm'}
MODEL_PATH = "models/traffic_sign_cnn.h5" 
CLASSES_PATH = "models/classes.txt"
# Confidence threshold for accepting predictions
CONFIDENCE_THRESHOLD = 0.60

# =======================================================
# 2. FLASK INITIALIZATION
# =======================================================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure the upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
    print(f"Created directory: {UPLOAD_FOLDER}")

# =======================================================
# 3. MODEL LOADING
# =======================================================
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model from {MODEL_PATH}: {e}")
    model = None

# Load class labels
def load_class_mapping(path=CLASSES_PATH):
    mapping = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if ":" in line:
                    idx, name = line.split(":", 1)
                    mapping[int(idx.strip())] = name.strip()
    except FileNotFoundError:
        print(f"Error: Classes file not found at {path}. Using default class names.")
    return mapping

classes = load_class_mapping()

# Helper function to check file extension
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# =======================================================
# 4. ROUTE DEFINITION
# =======================================================
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    uploaded_image = None
    error_message = None
    temp_uploaded_image = None 

    if request.method == "POST":
        file = request.files.get("image")

        if not file or file.filename == "":
            error_message = "Please choose an image file before submitting"
        elif not allowed_file(file.filename):
            allowed_list = ", ".join(sorted(ALLOWED_EXTENSIONS))
            error_message = f"Unsupported file type. Allowed types: {allowed_list}"
        else:
            # 1. Secure filename and save
            filename = secure_filename(file.filename)
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(image_path)
            
            # Store the path for the left panel, regardless of validation outcome
            temp_uploaded_image = image_path.replace('\\', '/')

            # 2. Prediction Logic
            if model:
                try:
                    # --- NEW ROBUST PREPROCESSING ---
                    img = Image.open(image_path)
                    
                    # Handle transparency (RGBA images) by converting to RGB with white background
                    if img.mode in ('RGBA', 'LA') or (img.mode == 'P' and 'transparency' in img.info):
                        # Create a white background
                        background = Image.new("RGB", img.size, (255, 255, 255))
                        
                        # Convert to RGBA if palette image is used, then paste
                        if img.mode == 'P':
                            img = img.convert('RGBA')
                        
                        background.paste(img, mask=img.split()[-1])
                        img = background
                        
                    # Final resize and conversion for the model
                    image = img.convert("RGB").resize((32, 32))
                    # --- END ROBUST PREPROCESSING ---
                    
                    img_array = np.array(image) / 255.0
                    img_input = np.expand_dims(img_array, axis=0)

                    # Predict
                    pred = model.predict(img_input)[0]
                    max_confidence = float(np.max(pred))
                    
                    # --- VALIDATION LOGIC: Check Confidence ---
                    if max_confidence < CONFIDENCE_THRESHOLD:
                        error_message = "Please upload traffic sign images only"
                        prediction = None 
                        confidence = None 
                        uploaded_image = None 
                    else:
                        # Standard prediction for a valid traffic sign
                        pred_class = int(np.argmax(pred))
                        confidence = max_confidence * 100
                        prediction = classes.get(pred_class, f"Class {pred_class}")
                        uploaded_image = temp_uploaded_image
                        
                except Exception as e:
                    print(f"Prediction error: {e}")
                    error_message = "Prediction Failed (Internal Error)"
                    uploaded_image = None
            else:
                error_message = "Model not loaded"
                uploaded_image = None
        
        # Pass all results to the template
        return render_template("index.html", prediction=prediction, confidence=confidence, image=uploaded_image, error=error_message, preview_image=temp_uploaded_image)

    # GET request or initial load
    return render_template("index.html", prediction=prediction, confidence=confidence, image=uploaded_image, error=error_message)

# =======================================================
# 5. RUN APP
# =======================================================
if __name__ == "__main__":
    app.run(debug=True)