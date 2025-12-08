from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import json
from transformers import pipeline
from deep_translator import GoogleTranslator

# Initialize the sentiment analysis pipeline
sentiment_pipeline = pipeline("text-classification", model="finiteautomata/bertweet-base-sentiment-analysis")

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
        
        # Auto-detect language and translate to English
        original_text = text
        translated_text = text
        detected_language = 'en'
        
        try:
            translator = GoogleTranslator(source='auto', target='en')
            translated_text = translator.translate(text)
            # If translation returns same text, it's likely already English
            if translated_text == text:
                detected_language = 'en (detected)'
            else:
                detected_language = 'auto-detected'
        except Exception as e:
            # If translation fails, continue with original text
            print(f"Translation error: {e}")
        
        # Use Hugging Face BERTweet model for sentiment analysis on English text
        predictions = sentiment_pipeline(translated_text)
        
        # Extract the prediction result
        prediction = predictions[0]
        label_raw = prediction['label'].lower()  # POS, NEG, or NEU
        score = prediction['score']
        
        # Map labels to readable format
        sentiment_map = {
            'pos': {'sentiment': 'positive', 'label': '😊 Positive'},
            'neg': {'sentiment': 'negative', 'label': '😞 Negative'},
            'neu': {'sentiment': 'neutral', 'label': '😐 Neutral'}
        }
        
        sentiment_info = sentiment_map.get(label_raw, {'sentiment': 'neutral', 'label': '😐 Neutral'})
        
        result = {
            'sentiment': sentiment_info['sentiment'],
            'label': sentiment_info['label'],
            'score': score,
            'original_text': original_text,
            'translated_text': translated_text if translated_text != original_text else None,
            'detected_language': detected_language
        }
        
        return JsonResponse(result)
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)

def home(request):
    """Serve the Vue.js frontend"""
    return render(request, 'index.html')