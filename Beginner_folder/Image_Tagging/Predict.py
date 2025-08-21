"""
1. The task at hand is to develop a practical solution for image 
   tagging by training a straightforward model. This model should 
   exhibit proficiency in categorizing images into elementary classes 
   like "cat," "dog," "car," etc., employing prominent libraries such as 
   TensorFlow or PyTorch. The overarching objective is to harness the 
   power of machine learning to create an effective and accessible 
   image classification system with real-world applicability across 
   various domains and use cases.
"""

import torch
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models import MobileNet_V2_Weights
from PIL import Image, UnidentifiedImageError
import gradio as gr
import requests

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
weights = MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights).to(device)
model.eval()
transform = weights.transforms()

# Load labels
class_names = requests.get(
    "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
).text.strip().split("\n")

# Prediction logic
def classify_uploaded_image(image):
    try:
        if image is None:
            return None, "⚠️ Please upload an image."
        image = image.convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            _, predicted = torch.max(output, 1)
        predicted_label = class_names[predicted.item()]
        return image, f"🔎 Predicted: {predicted_label}"
    except UnidentifiedImageError:
        return None, "❌ Cannot process the image."
    except Exception as e:
        return None, f"❌ Error: {str(e)}"

# GUI with enhanced container background
with gr.Blocks(css="""
body {
    background: linear-gradient(135deg, #e0f7fa, #d1c4e9);
}
#app {
    max-width: 850px;
    margin: 40px auto;
    border-radius: 20px;
    background: rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(15px);
    -webkit-backdrop-filter: blur(15px);
    box-shadow: 0 10px 40px rgba(0,0,0,0.2);
    padding: 30px;
    font-family: 'Segoe UI', sans-serif;
    border: 1px solid rgba(255, 255, 255, 0.3);
}
h1 {
    text-align: center;
    font-size: 2.2rem;
    background: linear-gradient(to right, #2c3e50, #4ca1af);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
}
.gr-button {
    background: #4ca1af !important;
    color: white !important;
    border-radius: 10px !important;
    font-weight: bold;
    padding: 10px 20px !important;
    transition: all 0.3s ease;
}
.gr-button:hover {
    background: #357a8d !important;
}
.gr-image {
    border-radius: 12px !important;
    box-shadow: 0 4px 12px rgba(0,0,0,0.05) !important;
}
""") as demo:

    with gr.Column(elem_id="app"):
        gr.Markdown("# 🧠 Smart Image Classifier")
        gr.Markdown("Upload or drag an image(e.g: 'Cat','Dog','Horse',etc.)")

        image_input = gr.Image(label="🖼️ Upload Image", type="pil", height=300, width=300)
        classify_btn = gr.Button("🚀 Predict")

        with gr.Row():
            output_img = gr.Image(label="🔍 Preview", type="pil", height=300, width=300)
            output_label = gr.Textbox(label="Result", placeholder="Model prediction will appear here...", interactive=False)

        classify_btn.click(fn=classify_uploaded_image, inputs=image_input, outputs=[output_img, output_label])

demo.launch()
