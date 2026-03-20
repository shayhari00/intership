from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
import joblib
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

class EmotionalPredictorAPI:
    def __init__(self):
        self.state_encoder = None
        self.scaler = None
        self.vectorizer = None
        self.encoders = {}
        self.state_model = None
        self.intensity_model = None
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

        # Decision mappings
        self.state_to_actions = {
            'anxious': ['box_breathing', 'grounding', 'yoga'],
            'calm': ['deep_work', 'light_planning', 'movement'],
            'excited': ['deep_work', 'movement', 'yoga'],
            'sad': ['journaling', 'sound_therapy', 'rest'],
            'neutral': ['light_planning', 'pause', 'movement']
        }

        self.time_based_actions = {
            'morning': ['deep_work', 'light_planning'],
            'afternoon': ['movement', 'yoga', 'pause'],
            'evening': ['rest', 'journaling', 'sound_therapy'],
            'night': ['rest', 'box_breathing']
        }

        self.intensity_to_timing = {
            'high': ['now', 'within_15_min'],
            'medium': ['within_15_min', 'later_today'],
            'low': ['later_today', 'tonight', 'tomorrow_morning']
        }

    def load_models(self):
        """Load pre-trained models and preprocessing objects"""
        try:
            self.state_model = joblib.load('models/state_model.pkl')
            self.intensity_model = joblib.load('models/intensity_model.pkl')
            self.vectorizer = joblib.load('models/vectorizer.pkl')
            self.state_encoder = joblib.load('models/state_encoder.pkl')
            self.scaler = joblib.load('models/scaler.pkl')
            self.encoders = joblib.load('models/encoders.pkl')
            print("Models loaded successfully")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False

    def preprocess_text(self, text):
        """Clean and preprocess journal text"""
        if pd.isna(text) or not text:
            return ""

        # Convert to lowercase
        text = str(text).lower()

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Tokenize and remove stopwords
        words = text.split()
        words = [self.lemmatizer.lemmatize(word) for word in words if word not in self.stop_words]

        return ' '.join(words)

    def preprocess_input(self, input_data):
        """Preprocess single input for prediction"""
        # Extract features
        journal_text = input_data.get('journal_text', '')
        ambience_type = input_data.get('ambience_type', 'forest')
        duration_min = input_data.get('duration_min', 30)
        sleep_hours = input_data.get('sleep_hours', 7)
        energy_level = input_data.get('energy_level', 3)
        stress_level = input_data.get('stress_level', 3)
        time_of_day = input_data.get('time_of_day', 'afternoon')
        previous_day_mood = input_data.get('previous_day_mood', 'neutral')
        face_emotion_hint = input_data.get('face_emotion_hint', 'neutral')
        reflection_quality = input_data.get('reflection_quality', 3)

        # Preprocess text
        processed_text = self.preprocess_text(journal_text)

        # Create dataframe for preprocessing
        df = pd.DataFrame([{
            'processed_text': processed_text,
            'ambience_type': ambience_type,
            'duration_min': duration_min,
            'sleep_hours': sleep_hours,
            'energy_level': energy_level,
            'stress_level': stress_level,
            'time_of_day': time_of_day,
            'previous_day_mood': previous_day_mood,
            'face_emotion_hint': face_emotion_hint,
            'reflection_quality': reflection_quality
        }])

        # Encode categorical variables
        for col in ['ambience_type', 'time_of_day', 'previous_day_mood', 'face_emotion_hint']:
            if col in self.encoders:
                df[f'{col}_encoded'] = self.encoders[col].transform(df[col])
            else:
                df[f'{col}_encoded'] = 0  # fallback

        # Scale numeric features
        numeric_cols = ['duration_min', 'sleep_hours', 'energy_level', 'stress_level', 'reflection_quality']
        if self.scaler:
            df[numeric_cols] = self.scaler.transform(df[numeric_cols])

        return df

    def predict_single(self, input_data):
        """Make prediction for single input"""
        try:
            # Preprocess input
            df = self.preprocess_input(input_data)

            # Prepare features
            X_text = self.vectorizer.transform(df['processed_text'])
            X_meta = df[['duration_min', 'sleep_hours', 'energy_level', 'stress_level',
                        'reflection_quality', 'ambience_type_encoded', 'time_of_day_encoded',
                        'previous_day_mood_encoded', 'face_emotion_hint_encoded']].values

            X = np.hstack([X_text.toarray(), X_meta])

            # Make predictions
            state_pred = self.state_model.predict(X)[0]
            state_pred_proba = self.state_model.predict_proba(X)[0]
            predicted_state = self.state_encoder.inverse_transform([state_pred])[0]

            intensity_pred = self.intensity_model.predict(X)[0]

            # Calculate confidence and uncertainty
            confidence = float(np.max(state_pred_proba))
            uncertain_flag = int(confidence < 0.6)

            # Make decision
            what_to_do, when_to_do = self.decide_action(
                predicted_state,
                intensity_pred,
                df.iloc[0]['stress_level'],
                df.iloc[0]['energy_level'],
                df.iloc[0]['time_of_day']
            )

            # Generate message
            message = self.generate_supportive_message(
                predicted_state,
                intensity_pred,
                what_to_do,
                when_to_do,
                confidence
            )

            return {
                'predicted_state': predicted_state,
                'predicted_intensity': round(float(intensity_pred), 1),
                'confidence': round(confidence, 3),
                'uncertain_flag': uncertain_flag,
                'what_to_do': what_to_do,
                'when_to_do': when_to_do,
                'supportive_message': message,
                'status': 'success'
            }

        except Exception as e:
            return {
                'error': str(e),
                'status': 'error'
            }

    def decide_action(self, predicted_state, intensity, stress_level, energy_level, time_of_day):
        """Decide what to do and when based on predictions and context"""
        # Determine intensity level
        if intensity >= 4:
            intensity_level = 'high'
        elif intensity >= 2.5:
            intensity_level = 'medium'
        else:
            intensity_level = 'low'

        # Get possible actions based on state
        possible_actions = self.state_to_actions.get(predicted_state, ['pause'])

        # Filter by time of day
        time_actions = self.time_based_actions.get(time_of_day, [])
        final_actions = [action for action in possible_actions if action in time_actions]

        if not final_actions:
            final_actions = possible_actions

        # Choose action based on stress and energy
        if stress_level >= 4:
            what_to_do = 'box_breathing' if 'box_breathing' in final_actions else final_actions[0]
        elif energy_level <= 2:
            what_to_do = 'rest' if 'rest' in final_actions else final_actions[0]
        else:
            what_to_do = np.random.choice(final_actions)

        # Determine timing
        timing_options = self.intensity_to_timing[intensity_level]
        when_to_do = np.random.choice(timing_options)

        return what_to_do, when_to_do

    def generate_supportive_message(self, predicted_state, intensity, what_to_do, when_to_do, confidence):
        """Generate a supportive message"""
        intensity_desc = "very" if intensity >= 4 else "somewhat" if intensity >= 3 else "slightly"

        if when_to_do == 'now':
            timing_text = "right now"
        elif when_to_do == 'within_15_min':
            timing_text = "within the next 15 minutes"
        elif when_to_do == 'later_today':
            timing_text = "later today"
        elif when_to_do == 'tonight':
            timing_text = "tonight"
        else:
            timing_text = "tomorrow morning"

        action_names = {
            'box_breathing': 'box breathing exercise',
            'journaling': 'journaling',
            'grounding': 'grounding exercise',
            'deep_work': 'deep work session',
            'yoga': 'yoga session',
            'sound_therapy': 'sound therapy',
            'light_planning': 'light planning',
            'rest': 'rest',
            'movement': 'movement activity',
            'pause': 'short pause'
        }

        action_text = action_names.get(what_to_do, what_to_do)

        if confidence > 0.8:
            message = f"You seem {intensity_desc} {predicted_state}. Let's try a {action_text} {timing_text}."
        elif confidence > 0.6:
            message = f"You might be feeling {intensity_desc} {predicted_state}. Consider a {action_text} {timing_text}."
        else:
            message = f"I'm not entirely sure, but you might benefit from a {action_text} {timing_text}."

        return message

# Global predictor instance
predictor = EmotionalPredictorAPI()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'message': 'ArvyaX Emotional Predictor API is running'
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Single prediction endpoint"""
    try:
        input_data = request.get_json()

        if not input_data:
            return jsonify({
                'error': 'No input data provided',
                'status': 'error'
            }), 400

        result = predictor.predict_single(input_data)
        return jsonify(result)

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """Batch prediction endpoint"""
    try:
        input_data = request.get_json()

        if not input_data or 'predictions' not in input_data:
            return jsonify({
                'error': 'No batch data provided. Use {"predictions": [input1, input2, ...]}',
                'status': 'error'
            }), 400

        results = []
        for i, single_input in enumerate(input_data['predictions']):
            result = predictor.predict_single(single_input)
            result['batch_index'] = i
            results.append(result)

        return jsonify({
            'results': results,
            'total_predictions': len(results),
            'status': 'success'
        })

    except Exception as e:
        return jsonify({
            'error': str(e),
            'status': 'error'
        }), 500

if __name__ == '__main__':
    # Load models on startup
    if predictor.load_models():
        print("Starting ArvyaX API server...")
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        print("Failed to load models. Please ensure model files exist in 'models/' directory.")