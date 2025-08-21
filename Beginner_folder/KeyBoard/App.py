import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import nltk
nltk.download('words')
from nltk.corpus import words
from spellchecker import SpellChecker
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch
import gradio as gr

# Setup
common_words = set(w.lower() for w in words.words())
spell = SpellChecker()
tokenizer = GPT2Tokenizer.from_pretrained("distilgpt2")
tokenizer.pad_token = tokenizer.eos_token
model = GPT2LMHeadModel.from_pretrained("distilgpt2")
model.eval()

def correct_text(text):
    return ' '.join([
        spell.correction(w).capitalize() if w.lower() not in common_words else w
        for w in text.split()
    ])

def predict_next_word(prompt):
    inputs = tokenizer(prompt, return_tensors='pt')
    outputs = model.generate(
        inputs['input_ids'],
        max_length=inputs['input_ids'].shape[1] + 5,
        do_sample=True, temperature=0.7, top_k=50, top_p=0.95,
        pad_token_id=tokenizer.pad_token_id
    )
    gen = tokenizer.decode(outputs[0], skip_special_tokens=True)
    next_words = gen[len(prompt):].strip().split()
    return next_words[0] if next_words else ""

def autocorrect_and_predict(text):
    corrected = correct_text(text)
    return corrected, predict_next_word(corrected)

def handle_keypress(current, caps, key):
    if key == "CAPS":
        return current, not caps, "🔠 ON" if not caps else "🔡 OFF"
    if key == "SPACE": char = " "
    elif key == "DELETE": char = ""
    else: char = key.upper() if caps else key.lower()
    updated = current + char if key != "DELETE" else current[:-1]
    return updated, caps, "🔠 ON" if caps else "🔡 OFF"

css = """
.key-btn { min-width:36px; height:36px; margin:2px; font-size:13px; font-weight:500;
border-radius:5px; background:#dfe6e9; color:#2d3436; border:1px solid #b2bec3;
box-shadow:0 1px 2px rgba(0,0,0,0.1); transition:0.2s; }
.key-btn:hover { background:#74b9ff; color:white; transform:scale(1.04); cursor:pointer; }
.key-row { display:flex; justify-content:center; flex-wrap:nowrap; }
.special-key { min-width:60px !important; }
.space-key { min-width:120px !important; }
"""

with gr.Blocks(css=css) as demo:
    gr.Markdown("### ⌨ Virtual Keyboard with Autocorrect & Next Word Prediction")

    caps_state = gr.State(False)
    input_box = gr.Textbox(label="Typed Sentence")
    corrected = gr.Textbox(label="Autocorrected Text", interactive=False)
    prediction = gr.Textbox(label="Predicted Next Word", interactive=False)
    caps_display = gr.Textbox(value="🔡 OFF", label="Caps Lock", interactive=False)

    input_box.change(autocorrect_and_predict, inputs=input_box, outputs=[corrected, prediction])

    keys = [
        list("QWERTYUIOP"),
        list("ASDFGHJKL"),
        list("ZXCVBNM"),
        ['CAPS', 'SPACE', 'DELETE']
    ]

    for row in keys:
        with gr.Row(elem_classes="key-row"):
            for key in row:
                kclass = "key-btn special-key" if key in ["CAPS", "DELETE"] else \
                         "key-btn space-key" if key == "SPACE" else "key-btn"
                btn = gr.Button(value=key, elem_classes=kclass)
                btn.click(handle_keypress, inputs=[input_box, caps_state, gr.Textbox(value=key, visible=False)],
                          outputs=[input_box, caps_state, caps_display])

demo.launch()
