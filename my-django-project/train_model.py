"""
Training script for fine-tuning RoBERTa for sentiment/stress detection
Usage: python train_model.py
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import numpy as np
import spacy

# Load spaCy model for negation detection
try:
    nlp = spacy.load('en_core_web_sm')
except:
    print("Installing spaCy model...")
    import os
    os.system('python -m spacy download en_core_web_sm')
    nlp = spacy.load('en_core_web_sm')

# ============================================
# Negation Handling Functions
# ============================================
def word_is_negated(word):
    """Check if a word is negated"""
    for child in word.children:
        if child.dep_ == 'neg':
            return True
    
    if word.pos_ in {'VERB', 'ADJ'}:
        for ancestor in word.ancestors:
            if ancestor.pos_ in {'VERB', 'ADJ'}:
                for child2 in ancestor.children:
                    if child2.dep_ == 'neg':
                        return True
    return False

def mark_negations_in_text(text):
    """Mark negations in text with broader scope - window-based + dependency parsing"""
    try:
        # Define negation patterns for quick lookup
        negation_patterns = ['not', "n't", 'no', 'never', 'neither', 'nobody', 
                            'nothing', 'nowhere', 'none', 'hardly', 'scarcely', 'barely']
        
        doc = nlp(text)
        modified_tokens = []
        
        for i, token in enumerate(doc):
            # Check if previous tokens contain negation within 3-word window
            is_negated = False
            for j in range(max(0, i-3), i):
                if doc[j].text.lower() in negation_patterns:
                    is_negated = True
                    break
            
            # Also use dependency parsing for more accurate detection
            if word_is_negated(token):
                is_negated = True
            
            # Mark important word types when negated
            if is_negated and token.pos_ in {'VERB', 'ADJ', 'ADV', 'NOUN'}:
                modified_tokens.append(f"NEG_{token.text}")
            else:
                modified_tokens.append(token.text)
        
        return " ".join(modified_tokens)
    except:
        return text  # Return original if processing fails

# ============================================
# Step 1: Prepare Your Dataset
# ============================================
# Create your dataset CSV with columns: 'text' and 'label'
# Example:
#   text,label
#   "I'm feeling overwhelmed and anxious",0
#   "I can do this! Feeling inspired",1
#   "I feel hopeless and sad",2
#
# Label mapping: 0 = stress, 1 = motivation, 2 = depression

def load_dataset(csv_path='dataset.csv'):
    """
    Load your dataset from CSV
    CSV should have columns: 'text' and 'label'
    """
    try:
        df = pd.read_csv(csv_path)
        print(f"Loaded {len(df)} samples from {csv_path}")
        print(f"Label distribution:\n{df['label'].value_counts()}")
        return df
    except FileNotFoundError:
        print(f"ERROR: {csv_path} not found!")
        print("Creating a sample dataset for demonstration...")
        
        # Sample data for demonstration (REPLACE WITH YOUR REAL DATA)
        sample_data = {
            'text': [
                "I'm so anxious and overwhelmed with everything",
                "I can do this! I believe in myself",
                "I feel so hopeless and empty inside",
                "You got this! Keep pushing forward",
                "The pressure is too much to handle",
                "Stay positive and keep going",
                "I feel worthless and don't want to do anything",
                "I'm stressed about deadlines and work",
                "Every day is a new opportunity to grow",
                "Nothing brings me joy anymore",
            ],
            'label': [0, 1, 2, 1, 0, 1, 2, 0, 1, 2]
        }
        df = pd.DataFrame(sample_data)
        df.to_csv(csv_path, index=False)
        print(f"Created sample {csv_path} - PLEASE REPLACE WITH YOUR REAL DATA!")
        return df

# ============================================
# Step 2: Create PyTorch Dataset
# ============================================
class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        
        # Preprocess with negation markers
        text = mark_negations_in_text(text)
        
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# ============================================
# Step 3: Training Function
# ============================================
def train_epoch(model, dataloader, optimizer, scheduler, device, class_weights=None):
    model.train()
    total_loss = 0
    
    # Define loss function with class weights
    if class_weights is not None:
        loss_fn = torch.nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss_fn = torch.nn.CrossEntropyLoss()
    
    progress_bar = tqdm(dataloader, desc="Training")
    for batch in progress_bar:
        optimizer.zero_grad()
        
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Calculate loss with class weights
        loss = loss_fn(outputs.logits, labels)
        total_loss += loss.item()
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        progress_bar.set_postfix({'loss': loss.item()})
    
    return total_loss / len(dataloader)

# ============================================
# Step 4: Evaluation Function
# ============================================
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            total_loss += outputs.loss.item()
            
            preds = torch.argmax(outputs.logits, dim=1)
            predictions.extend(preds.cpu().numpy())
            true_labels.extend(labels.cpu().numpy())
    
    accuracy = np.mean(np.array(predictions) == np.array(true_labels))
    return total_loss / len(dataloader), accuracy

# ============================================
# Step 5: Main Training Script
# ============================================
def main():
    # Configuration
    BATCH_SIZE = 16
    EPOCHS = 3  # Increased from 3 to 5 for better learning
    LEARNING_RATE = 2e-5
    MAX_LENGTH = 128
    NUM_LABELS = 3  # stress (0), motivation (1), depression (2)
    MODEL_SAVE_PATH = "./fine_tuned_model"
    
    # Load dataset
    df = load_dataset('dataset.csv')
    
    # Split dataset
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        df['text'].values,
        df['label'].values,
        test_size=0.2,
        random_state=42
    )
    
    print(f"\nTraining samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    
    # Calculate class weights to handle imbalance
    from sklearn.utils.class_weight import compute_class_weight
    class_weights_array = compute_class_weight(
        'balanced',
        classes=np.unique(train_labels),
        y=train_labels
    )
    class_weights = torch.tensor(class_weights_array, dtype=torch.float)
    print(f"\nClass weights: {class_weights}")
    print(f"  Stress (0): {class_weights[0]:.4f}")
    print(f"  Motivation (1): {class_weights[1]:.4f}")
    print(f"  Depression (2): {class_weights[2]:.4f}")
    
    # Initialize tokenizer and model
    print("\nLoading RoBERTa base model...")
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    model = RobertaForSequenceClassification.from_pretrained(
        "roberta-base",
        num_labels=NUM_LABELS
    )
    
    # Add negation-specific tokens to vocabulary for better learning
    print("Adding negation tokens to vocabulary...")
    negation_tokens = ['NEG_happy', 'NEG_good', 'NEG_sad', 'NEG_bad', 'NEG_like', 'NEG_want', 
                       'NEG_love', 'NEG_hate', 'NEG_great', 'NEG_fine', 'NEG_okay', 'NEG_better',
                       'NEG_easy', 'NEG_stressed', 'NEG_anxious', 'NEG_depressed', 'NEG_motivated',
                       'NEG_confident', 'NEG_hopeful', 'NEG_worried', 'NEG_scared', 'NEG_angry',
                       'NEG_feel', 'NEG_feeling', 'NEG_think', 'NEG_care', 'NEG_help']
    num_added = tokenizer.add_tokens(negation_tokens)
    model.resize_token_embeddings(len(tokenizer))
    print(f"Added {num_added} negation tokens to vocabulary")
    
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    model.to(device)
    
    # Move class weights to device
    class_weights = class_weights.to(device)
    
    # Create datasets
    train_dataset = SentimentDataset(train_texts, train_labels, tokenizer, MAX_LENGTH)
    val_dataset = SentimentDataset(val_texts, val_labels, tokenizer, MAX_LENGTH)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
    
    # Setup optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,
        num_training_steps=total_steps
    )
    
    # Training loop
    best_accuracy = 0
    print("\n" + "="*50)
    print("Starting Training...")
    print("="*50)
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        print("-" * 50)
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, class_weights)
        val_loss, val_accuracy = evaluate(model, val_loader, device)
        
        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.4f}")
        
        # Save best model
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            print(f"\nSaving best model (accuracy: {val_accuracy:.4f})...")
            model.save_pretrained(MODEL_SAVE_PATH)
            tokenizer.save_pretrained(MODEL_SAVE_PATH)
    
    print("\n" + "="*50)
    print(f"Training completed! Best accuracy: {best_accuracy:.4f}")
    print(f"Model saved to: {MODEL_SAVE_PATH}")
    print("="*50)

if __name__ == "__main__":
    main()

# ============================================
# Example test code (use test_model.py instead)
# ============================================
# Uncomment below to test the model after training
"""
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import torch

# Load your trained model
tokenizer = RobertaTokenizer.from_pretrained("./fine_tuned_model")
model = RobertaForSequenceClassification.from_pretrained("./fine_tuned_model")

# Test texts
texts = [
    "I'm so stressed and anxious about everything",
    "You can do this! I believe in you!",
    "I feel hopeless and empty inside",
    "I not happy but she very happy"
]

for text in texts:
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    outputs = model(**inputs)
    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
    predicted_class = torch.argmax(predictions, dim=-1).item()
    confidence = predictions[0][predicted_class].item()
    
    labels = ['😰 Stress', '💪 Motivation', '😔 Depression']
    print(f"\nText: {text}")
    print(f"Prediction: {labels[predicted_class]}")
    print(f"Confidence: {confidence:.2%}")
"""
