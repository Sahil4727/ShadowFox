import streamlit as st
import torch
from transformers import BertTokenizer, BertForMaskedLM

# ----------------- Load Model -----------------
@st.cache_resource
def load_model():
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    mask_model = BertForMaskedLM.from_pretrained("bert-base-uncased")
    return tokenizer, mask_model

tokenizer, mask_model = load_model()

# ----------------- Custom CSS for Ocean Theme -----------------
st.markdown("""
    <style>
        body {
            background: linear-gradient(to right, #2c3e50, #3498db, #6dd5fa, #a1c4fd);
            font-family: 'Segoe UI', sans-serif;
        }
        .stButton > button {
            background: linear-gradient(45deg, #2980b9, #6dd5fa);
            color: white;
            border-radius: 12px;
            border: none;
            padding: 0.6em 1.2em;
            font-size: 1em;
            transition: 0.3s;
        }
        .stButton > button:hover {
            transform: scale(1.05);
            background: linear-gradient(45deg, #3498db, #2c3e50);
        }
        .example-box {
            background-color: #f0f8ff;
            padding: 12px;
            border-radius: 10px;
            margin-bottom: 10px;
        }
        .info-box {
            background-color: #eaf6ff;
            padding: 15px;
            border-radius: 10px;
            margin: 10px 0;
            border-left: 6px solid #3498db;
        }
    </style>
""", unsafe_allow_html=True)

# ----------------- Helper Functions -----------------
def predict_masked_word(sentence):
    inputs = tokenizer(sentence, return_tensors="pt")
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
    with torch.no_grad():
        outputs = mask_model(**inputs)
        predictions = outputs.logits
    mask_token_logits = predictions[0, mask_token_index, :]
    top_tokens = torch.topk(mask_token_logits, 3, dim=1).indices[0].tolist()
    return [tokenizer.decode([t]) for t in top_tokens]

def tourism_summary(destination):
    summaries = {
        "bali": "Bali is a world-renowned destination famous for its beaches, temples, and vibrant culture. It attracts millions of tourists every year for both relaxation and adventure.",
        "paris": "Paris is known as the city of love, celebrated for its art, fashion, gastronomy, and landmarks like the Eiffel Tower and Louvre Museum.",
        "switzerland": "Switzerland is famous for its breathtaking Alps, luxury resorts, chocolates, and as a paradise for skiing and hiking."
    }
    return summaries.get(destination.lower(), f"{destination} is a beautiful destination with unique attractions and cultural significance.")

# ----------------- App Layout -----------------
st.title("🌊 Destination Explorer")
st.subheader("Discover destinations powered by insights")

tab1, tab2, tab3 = st.tabs(["📝 Masked Word Prediction", "🌐 Tourism Summary", "ℹ️ Project Notes"])

# -------- Tab 1: Masked Word Prediction --------
with tab1:
    st.write("Below are *static examples* showcasing masked word prediction:")

    examples = [
        "Bali is famous for its beautiful [MASK].",
        "Tourists love tasting delicious [MASK] in Paris."
    ]

    for ex in examples:
        st.markdown(f"<div class='example-box'>💡 Example: <b>{ex}</b></div>", unsafe_allow_html=True)
        predictions = predict_masked_word(ex)
        st.write("🔮 Top Predictions:")
        for p in predictions:
            st.success(f" {p}")

# -------- Tab 2: Tourism Summary --------
with tab2:
    st.write("Get a quick summary of a tourism destination:")
    destination = st.text_input("Enter a destination (e.g., Bali, Paris, Switzerland)")
    if st.button("Generate Summary"):
        summary = tourism_summary(destination)
        st.success(summary)

# -------- Tab 3: Project Notes --------
with tab3:
    st.markdown("<div class='info-box'>", unsafe_allow_html=True)
    st.markdown("""
    **1. Why a Basic GUI?**  
    Since the tourism BERT model is trained on a large dataset, advancing it further for tasks like question answering would require classification models and GPU resources, which are not available on our laptop.  
    👉 Therefore, we created this basic GUI as a testing framework.  
    """)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("<div class='info-box'>", unsafe_allow_html=True)
    st.markdown("""
    **2. 🚫 Why No QA (Question Answering)?**  
    - QA models like *BERT-large* or *DistilBERT-QA* require high memory (RAM/VRAM).  
    - Since this project is designed to run on **CPU without GPU**, loading QA models would crash with memory errors.  

    ✅ Therefore, only **Masked Word Prediction** and **Tourism Summaries** are included to keep it lightweight and CPU-friendly.
    """)
    st.markdown("</div>", unsafe_allow_html=True)
