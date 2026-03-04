import streamlit as st
from transformers import T5Tokenizer, T5ForConditionalGeneration
import torch

st.title("🌍 English → German Translator (T5 Manual Method)")

# ---------------------------------------------------
# Load Model Manually
# ---------------------------------------------------
@st.cache_resource
def load_model():
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    return tokenizer, model

tokenizer, model = load_model()

# ---------------------------------------------------
# User Input
# ---------------------------------------------------
text = st.text_area("Enter English text:")

if st.button("Translate"):

    if text.strip() != "":
        
        # T5 needs prefix
        input_text = "translate English to German: " + text
        
        input_ids = tokenizer.encode(input_text, return_tensors="pt") #"pt" means PyTorch tensor

        outputs = model.generate(
            input_ids,
            max_length=100, #Model will not generate more than 100 words/tokens
            num_beams=4,
            early_stopping=True
        )

        translated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

        st.subheader("🇩🇪 German Translation:")
        st.write(translated_text)
        
    else:
        st.warning("Please enter text.")