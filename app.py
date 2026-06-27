import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

st.set_page_config(page_title="Twitter Sentiment Analyzer", page_icon="🤖")
st.title("🐦 Twitter Sentiment Analysis App")
st.write("Fine-tuned DistilBERT model ke sath text ka sentiment analyze karein.")

# Model Load karein
@st.cache_resource
def load_model():
    model_path = "./model/sentiment_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model

try:
    tokenizer, model = load_model()
    
    # User Input
    user_text = st.text_area("Apna Tweet ya Text yahan likhein:", "I am having a fantastic day!")
    
    if st.button("Analyze Sentiment"):
        if user_text.strip() == "":
            st.warning("Kuch toh likhein!")
        else:
            inputs = tokenizer(user_text, return_tensors="pt", truncation=True, padding=True)
            with torch.no_grad():
                outputs = model(**inputs)
            
            pred = torch.argmax(outputs.logits, dim=1).item()
            labels = {0: "Negative ❌", 1: "Neutral 😐", 2: "Positive ✅"}
            colors = {0: "red", 1: "orange", 2: "green"}
            
            st.markdown(f"### Sentiment: :{colors[pred]}[{labels[pred]}]")
            
except Exception as e:
    st.error("Pehle `train.py` run karke model save karein!")