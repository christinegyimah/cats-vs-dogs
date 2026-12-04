from pathlib import Path
from flask import Flask, request, render_template
from PIL import Image

# .\.venv\Scripts\python.exe -m flask --app app run

import tensorflow as tf

model_path= Path(__file__).with_name("cats_vs_dogs_epoch3.keras")
model= tf.keras.models.load_model(model_path, compile=False)
print("Model loaded: ", model.input_shape, "->", model.output_shape)

app=Flask(__name__)
app.config["MAX_CONTENT_LENGTH"]= 8 * 1024 * 1024

@app.errorhandler(413)
def upload_too_large(error):
    return {"error": "The upload exceeds the 8 MiB limit."}, 413

@app.get("/health")
def health():
    return {"status": "ready"}

@app.post("/predict")
def predict():
    image= request.files.get("image")

    if image is None or not image.filename:
        return {"error": "Please upload an image."}, 400

    try:
        with Image.open(image.stream, formats=("JPEG", "PNG")) as photo:
            if photo.width * photo.height > 20000000:
                return {"error": "Image must be 20 megapixels or smaller."}, 400
            photo.load()
            prepared= photo.convert("RGB").resize(
                (128,128), resample=Image.Resampling.BILINEAR
            )
    except (OSError, Image.DecompressionBombError):
        return {"error": "Please upload a readable JPEG or PNG image."}, 400
        
    pixels= tf.keras.utils.img_to_array(prepared)
    batch= tf.expand_dims(pixels, axis=0)
    scores= model.predict(batch, verbose=0)
    dog_score= float(scores[0][0])
    label="Dog" if dog_score>0.5 else "Cat"
    return {"label": label, "dog_score": dog_score}

@app.get("/")
def index():
    return render_template("index.html")