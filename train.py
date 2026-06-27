import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    TrainingArguments, 
    Trainer,
    DataCollatorWithPadding
)
import evaluate
from sklearn.metrics import classification_report, confusion_matrix

# ==========================================
# 1. Device Setup (GPU check)
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Using device: {device}")

# ==========================================
# 2. Dataset aur Tokenizer Load Karna
# ==========================================
print("📥 Loading Twitter Sentiment dataset...")
# Is dataset mein 3 classes hain: 0=Negative, 1=Neutral, 2=Positive
dataset = load_dataset("cardiffnlp/tweet_eval", "sentiment")

print("🤖 Loading DistilBERT Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

# ==========================================
# 3. Preprocessing (Tokenization)
# ==========================================
def tokenize_function(examples):
    return tokenizer(examples["text"], truncation=True)

print("🧹 Tokenizing dataset...")
tokenized_datasets = dataset.map(tokenize_function, batched=True)

# Dynamic padding ke liye collator (Memory bachata hai)
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Training fast karne ke liye hum chota subset le rahe hain
train_subset = tokenized_datasets["train"].shuffle(seed=42).select(range(5000))
eval_subset = tokenized_datasets["validation"].shuffle(seed=42).select(range(1000))

# ==========================================
# 4. Model Load Karna (Multi-class: 3 Labels)
# ==========================================
print("📦 Loading Pretrained DistilBERT Model...")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", 
    num_labels=3  # Negative, Neutral, Positive
).to(device)

# ==========================================
# 5. Evaluation Metrics (Accuracy & F1)
# ==========================================
accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_metric.compute(predictions=predictions, references=labels)["accuracy"]
    f1 = f1_metric.compute(predictions=predictions, references=labels, average="macro")["f1"]
    
    return {"accuracy": acc, "f1_macro": f1}

# ==========================================
# 6. Training Configuration
# ==========================================
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=2,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    logging_dir="./logs",
    fp16=torch.cuda.is_available()  # Agar GPU hai toh training fast hogi
)

# ==========================================
# 7. Trainer Initialize aur Train
# ==========================================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_subset,
    eval_dataset=eval_subset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

print("🏋️‍♂️ Training started... (Isme thoda time lag sakta hai)")
trainer.train()

# ==========================================
# 8. Evaluation & Confusion Matrix
# ==========================================
print("\n📊 Evaluating Model...")
predictions = trainer.predict(eval_subset)
preds = np.argmax(predictions.predictions, axis=-1)

print("\n📜 Classification Report:")
print(classification_report(eval_subset["label"], preds, target_names=["Negative", "Neutral", "Positive"]))

# ==========================================
# 9. Model Save Karna
# ==========================================
print("💾 Saving fine-tuned model and tokenizer...")
model.save_pretrained("./model/sentiment_model")
tokenizer.save_pretrained("./model/sentiment_model")
print("✅ Training complete and model saved inside './model/sentiment_model'!")