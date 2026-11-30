import os
import json
from PIL import Image

import numpy as np
import tensorflow as tf
import streamlit as st


working_dir = os.path.dirname(os.path.abspath(__file__))
model_path = f"{working_dir}/trained_model/plant_disease_prediction_model.h5"


# The model was saved with a newer Keras that adds `quantization_config`
# to Dense layers. Older Keras doesn't recognize it, so we accept and ignore it.
class PatchedDense(tf.keras.layers.Dense):
    def __init__(self, *args, quantization_config=None, **kwargs):
        super().__init__(*args, **kwargs)


@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        model_path,
        compile=False,
        custom_objects={"Dense": PatchedDense},
    )


model = load_model()

# loading the class names
with open(f"{working_dir}/class_indices.json") as f:
    class_indices = json.load(f)


# Function to Load and Preprocess the Image using Pillow
def load_and_preprocess_image(image_path, target_size=(224, 224)):
    img = Image.open(image_path).convert("RGB")  # handles PNGs with alpha / grayscale
    img = img.resize(target_size)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array.astype('float32') / 255.
    return img_array

# Function to Predict the Class of an Image
def predict_image_class(model, image_path, class_indices, top_k=3):
    preprocessed_img = load_and_preprocess_image(image_path)
    predictions = model.predict(preprocessed_img)[0]  # shape: (num_classes,)

    # indices of the top_k highest probabilities, best first
    top_indices = np.argsort(predictions)[::-1][:top_k]
    results = [
        (class_indices[str(i)], float(predictions[i]) * 100)
        for i in top_indices
    ]
    return results  # [(name, confidence_percent), ...]


# Streamlit App
st.title('Plant Disease Classifier')

uploaded_image = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_image is not None:
    image = Image.open(uploaded_image)
    col1, col2 = st.columns(2)

    with col1:
        resized_img = image.resize((150, 150))
        st.image(resized_img)

    with col2:
        if st.button('Classify'):
            results = predict_image_class(model, uploaded_image, class_indices)

            best_name, best_conf = results[0]
            st.success(f'Prediction: {best_name.replace("___", " - ").replace("_", " ")}')
            st.metric("Confidence", f"{best_conf:.2f}%")

            if best_conf < 60:
                st.warning("Low confidence. Try a clearer, closer photo of a single leaf.")

            st.write("**Top 3 predictions**")
            for name, conf in results:
                st.write(f'{name.replace("___", " - ").replace("_", " ")}: {conf:.2f}%')
                st.progress(min(int(conf), 100))