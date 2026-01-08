from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
from transformers import RobertaTokenizer, RobertaForSequenceClassification
import torch
from deep_translator import GoogleTranslator
import os
import spacy

# =============================
# Preprocessing Dictionaries
# =============================
import csv

# Load Malay slang dictionary
from Dataset.malayslangdict import malayslangdict

# Load English abbreviations/slang
def load_csv_dict(filepath, key_col=0, value_col=1):
    d = {}
    with open(filepath, encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) > max(key_col, value_col):
                d[row[key_col].strip().lower()] = row[value_col].strip()
    return d

english_abbrev = load_csv_dict('Dataset/English Abbreviations and Slang.csv')
contractions = load_csv_dict('Dataset/contractions English.csv', 0, 1)


# Load emoji to emotion mapping from EmoTag1200-scores-details_Github.csv
def load_emoji_emotion_dict(filepath):
    emoji_emotion = {}
    emotions = ['anger', 'anticipation', 'disgust', 'fear', 'joy', 'sadness', 'surprise', 'trust']
    with open(filepath, encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            emoji = row['emoji']
            scores = {emotion: float(row[emotion]) for emotion in emotions}
            main_emotion = max(scores, key=scores.get)
            emoji_emotion[emoji] = main_emotion
    return emoji_emotion

emoji_dict = load_emoji_emotion_dict('Dataset/EmoTag1200-scores-details_Github.csv')

# =============================
# Preprocessing Functions
# =============================
import re

def convert_emoji_to_text(text):
    # Replace each emoji in the text with its mapped emotion
    for emoji, emotion in emoji_dict.items():
        if emoji in text:
            text = text.replace(emoji, f' {emotion} ')
    return text

def normalize_slang(text):
    words = text.split()
    return ' '.join([malayslangdict.get(w.lower(), w) for w in words])

def expand_abbreviations(text):
    words = text.split()
    return ' '.join([english_abbrev.get(w.lower(), w) for w in words])

def expand_contractions(text):
    # Simple word-level replacement
    words = text.split()
    expanded = []
    for w in words:
        lw = w.lower()
        if lw in contractions:
            expanded.append(contractions[lw])
        else:
            expanded.append(w)
    return ' '.join(expanded)

def preprocess_text(text):
    text = convert_emoji_to_text(text)
    text = normalize_slang(text)
    text = expand_abbreviations(text)
    text = expand_contractions(text)
    return text

# Load spaCy for negation detection
try:
    nlp = spacy.load('en_core_web_sm')
except:
    print("Installing spaCy model...")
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
        negation_patterns = ['not', "n't", 'no', 'never', 'neither', 'nobody', 
                            'nothing', 'nowhere', 'none', 'hardly', 'scarcely', 'barely']
        
        doc = nlp(text)
        modified_tokens = []
        
        for i, token in enumerate(doc):
            is_negated = False
            for j in range(max(0, i-3), i):
                if doc[j].text.lower() in negation_patterns:
                    is_negated = True
                    break
            
            if word_is_negated(token):
                is_negated = True
            
            if is_negated and token.pos_ in {'VERB', 'ADJ', 'ADV', 'NOUN'}:
                modified_tokens.append(f"NEG_{token.text}")
            else:
                modified_tokens.append(token.text)
        
        return " ".join(modified_tokens)
    except:
        return text

# Initialize RoBERTa model and tokenizer
# Use your custom trained model if it exists, otherwise use base model
model_path = "./fine_tuned_model"  # Path to your trained model
if os.path.exists(model_path):
    print("✅ Loading YOUR TRAINED MODEL from ./fine_tuned_model")
    tokenizer = RobertaTokenizer.from_pretrained(model_path)
    model = RobertaForSequenceClassification.from_pretrained(model_path)
    print("✅ Custom model loaded successfully!")
else:
    print("⚠️ Trained model not found, using base roberta-base")
    # Fallback to base model (requires training first)
    tokenizer = RobertaTokenizer.from_pretrained("roberta-base")
    model = RobertaForSequenceClassification.from_pretrained("roberta-base", num_labels=3)

# Move model to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()  # Set to evaluation mode

def api_data(request):
    """API endpoint that returns JSON data for Vue.js"""
    data = {
        'message': 'Hello from Django!',
        'status': 'success',
        'items': [
            {'id': 1, 'name': 'Item 1', 'description': 'First item'},
            {'id': 2, 'name': 'Item 2', 'description': 'Second item'},
            {'id': 3, 'name': 'Item 3', 'description': 'Third item'},
        ]
    }
    return JsonResponse(data)

@csrf_exempt
def sentiment_analysis(request):
    """API endpoint for sentiment analysis using Hugging Face BERTweet"""
    if request.method != 'POST':
        return JsonResponse({'error': 'Only POST method is allowed'}, status=405)
    
    try:
        data = json.loads(request.body)
        text = data.get('text', '').strip()
        
        if not text:
            return JsonResponse({'error': 'Text is required'}, status=400)
        
        # =============================
        # Preprocessing pipeline
        # =============================
        preprocessed_text = preprocess_text(text)
        original_text = text
        translated_text = preprocessed_text
        detected_language = 'en'
        # Translate to English if needed
        try:
            translator = GoogleTranslator(source='auto', target='en')
            translated = translator.translate(preprocessed_text)
            if translated != preprocessed_text:
                translated_text = translated
                detected_language = 'auto-detected'
            else:
                detected_language = 'en (detected)'
        except Exception as e:
            print(f"Translation error: {e}")

        print("Preprocessed:", preprocessed_text)
        print("Translated:", translated_text)

        # Use RoBERTa model directly for sentiment analysis on English text
        print(f"🔥 Using CUSTOM TRAINED MODEL for prediction: '{translated_text[:50]}...'")
        # Apply negation handling before tokenization
        processed_text = mark_negations_in_text(translated_text)
        print(f"📝 After negation processing: '{processed_text[:50]}...'")
        # Tokenize the processed text
        inputs = tokenizer(processed_text, return_tensors="pt", truncation=True, padding=True, max_length=512)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        # Get model predictions
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        predicted_class = torch.argmax(predictions, dim=-1).item()
        score = predictions[0][predicted_class].item()
        label_map = ['stress', 'motivation', 'depression']
        label_raw = label_map[predicted_class]
        sentiment_map = {
            'stress': {'sentiment': 'stress', 'label': '😰 Stress'},
            'motivation': {'sentiment': 'motivation', 'label': '💪 Motivation'},
            'depression': {'sentiment': 'depression', 'label': '😔 Depression'}
        }
        sentiment_info = sentiment_map.get(label_raw, {'sentiment': 'stress', 'label': '😰 Stress'})
        print(f"✅ Prediction: {sentiment_info['label']} (confidence: {score:.2%})")
        result = {
            'sentiment': sentiment_info['sentiment'],
            'label': sentiment_info['label'],
            'score': score,
            'original_text': original_text,
            'translated_text': translated_text if translated_text != original_text else None,
            'detected_language': detected_language,
            'model_info': '🎯 Custom Trained Model (Stress/Motivation/Depression)'
        }
        return JsonResponse(result)
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def home(request):
    """Serve the Vue.js frontend"""
    return render(request, 'index.html')