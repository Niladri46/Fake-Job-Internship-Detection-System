import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch

print("Loading dataset...")
# Load dataset from your dataset folder
df = pd.read_csv('dataset/fake_job_postings.csv')

# Combine text fields into a single column
df['text'] = (
    df['title'].fillna('') + ' ' +
    df['company_profile'].fillna('') + ' ' +
    df['description'].fillna('') + ' ' +
    df['requirements'].fillna('')
)

# Keep only necessary columns and drop missing values
# Keep only necessary columns, drop missing values, and rename 'fraudulent' to 'labels'
df = df[['text', 'fraudulent']].dropna()
df = df.rename(columns={'fraudulent': 'labels'})

# For a quick initial run, we can sample a subset (e.g., 5,000 rows) so it trains faster on a CPU. 
# Remove this line later if you want to train on the full dataset!
df = df.sample(n=5000, random_state=42)

# Split into training and testing sets
train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

# Convert to Hugging Face Dataset format
train_dataset = Dataset.from_pandas(train_df)
test_dataset = Dataset.from_pandas(test_df)

print("Tokenizing text using DistilBERT tokenizer...")
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=256)

train_tokenized = train_dataset.map(tokenize_function, batched=True)
test_tokenized = test_dataset.map(tokenize_function, batched=True)

print("Loading pre-trained DistilBERT model...")
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# Define training arguments
training_args = TrainingArguments(
    output_dir='./results',
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=1,  # Set to 2 or 3 for higher accuracy if you have a GPU
    weight_decay=0.01,
    logging_steps=50,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_tokenized,
    eval_dataset=test_tokenized,
)

print("Starting model fine-tuning (this may take a few minutes)...")
trainer.train()

print("Saving fine-tuned BERT model and tokenizer...")
model.save_pretrained('models/bert_fake_job_model')
tokenizer.save_pretrained('models/bert_fake_job_model')

print("Training complete! Model saved successfully to 'models/bert_fake_job_model'.")