"""Fruit ripeness classifier: Gradio app (CS455L Week 4).
Pre-processing is identical to training: RGB image -> resize to 160x160 (PIL default filter, as in the
training crops) -> float32 0-255. The saved model contains its own Resizing/Rescaling layers.
"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
import gradio as gr
from tensorflow import keras
from PIL import Image
from matplotlib import colormaps

HERE = Path(__file__).parent
MODEL = keras.models.load_model(HERE / "best_model.keras", compile=False)
IMG = int(MODEL.input_shape[1])                       # 160 in training
CLASS_NAMES = json.loads((HERE / "class_names.json").read_text())
LOW_CONF = 0.50


def preprocess(img: Image.Image) -> np.ndarray:
    """Same steps as training: RGB, resize to IMG x IMG. Returns float32 array (IMG, IMG, 3), values 0-255."""
    return np.asarray(img.convert("RGB").resize((IMG, IMG))).astype("float32")


def gradcam(x: np.ndarray):
    """Grad-CAM on the layer named 'feat_out' (last conv feature map). Returns (heat map 0-1, probabilities)."""
    xt = tf.convert_to_tensor(x[None]); feats = None
    with tf.GradientTape() as tape:
        h = xt
        for layer in MODEL.layers:
            h = layer(h, training=False)
            if layer.name == "feat_out":
                feats = h
        cls = int(tf.argmax(h[0])); score = h[:, cls]
    g = tape.gradient(score, feats)
    w = tf.reduce_mean(g, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * feats, axis=-1))[0].numpy()
    return cam / (cam.max() + 1e-8), h[0].numpy()


def predict(img: Image.Image):
    """One function: input image -> {class: confidence}, Grad-CAM overlay, message."""
    if img is None:
        return None, None, "Please upload a photo of a single strawberry or avocado."
    x = preprocess(img)
    cam, probs = gradcam(x)
    heat = tf.image.resize(cam[..., None], (IMG, IMG)).numpy()[..., 0]
    overlay = (0.6 * x + 0.4 * (colormaps["jet"](heat)[..., :3] * 255)).clip(0, 255).astype("uint8")
    top = int(np.argmax(probs))
    msg = f"Prediction: **{CLASS_NAMES[top]}** ({probs[top]:.0%} confidence)."
    if probs[top] < LOW_CONF:
        msg += " Low confidence: retake the photo (single fruit, close-up, good light)."
    return {CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)}, overlay, msg


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload a close-up photo of one fruit"),
    outputs=[gr.Label(num_top_classes=3, label="Ripeness class"),
             gr.Image(label="Grad-CAM (where the model looked)"),
             gr.Markdown()],
    title="Fruit ripeness classifier (strawberry and avocado)",
    description="Deep learning project, CS455L. Upload one fruit, close-up. Not for safety-critical food decisions.",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
