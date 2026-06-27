import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Device check
device = "cuda" if torch.cuda.is_available() else "cpu"

# 1. Saved Model aur Tokenizer Load Karein
print("🔄 Loading your fine-tuned model...")
model_path = "./model/sentiment_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device)

# Label Mapping (Dataset ke mutabik)
labels_map = {0: "Negative ❌", 1: "Neutral 😐", 2: "Positive ✅"}

# 2. Prediction Function
def predict_tweet_sentiment(text):
    model.eval()
    
    # Text ko tokenise karein aur sahi device par bhejein
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
        
    # Highest probability waala index nikalwein
    pred_class = torch.argmax(outputs.logits, dim=1).item()
    return labels_map[pred_class]

# 3. Test Karein
print("\n--- Test Predictions ---")
sentences = [
    "I absolutely love the new design of this app!",
    "The weather is okay today, nothing special.",
    "This is the worst service I have ever experienced. Disappointed."
]

for text in sentences:
    result = predict_tweet_sentiment(text)
    print(f"Input: \"{text}\"")
    print(f"Output: {result}\n")