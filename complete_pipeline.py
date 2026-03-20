import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import warnings
warnings.filterwarnings('ignore')

# Download NLTK data
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)

class EmotionalStatePredictor:
    def __init__(self):
        self.state_encoder = LabelEncoder()
        self.text_vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.state_model = xgb.XGBClassifier(objective='multi:softmax', num_class=5, random_state=42)
        self.intensity_model = xgb.XGBRegressor(random_state=42)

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

    def preprocess_text(self, text):
        """Clean and preprocess journal text"""
        if pd.isna(text):
            return ""

        # Convert to lowercase
        text = str(text).lower()

        # Remove special characters and numbers
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Tokenize and remove stopwords
        stop_words = set(stopwords.words('english'))
        lemmatizer = WordNetLemmatizer()

        words = text.split()
        words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]

        return ' '.join(words)

    def load_data(self, train_url, test_url):
        """Load training and test data from Google Sheets"""
        try:
            # Load training data
            self.train_df = pd.read_csv(train_url.replace('/edit?usp=sharing', '/export?format=csv'))
            print(f"Training data loaded: {len(self.train_df)} samples")

            # Load test data
            self.test_df = pd.read_csv(test_url.replace('/edit?usp=sharing', '/export?format=csv'))
            print(f"Test data loaded: {len(self.test_df)} samples")

        except Exception as e:
            print(f"Error loading data: {e}")
            # Create sample data for demonstration
            self.create_sample_data()

    def create_sample_data(self):
        """Create sample data for demonstration"""
        np.random.seed(42)

        # Sample emotional states
        states = ['anxious', 'calm', 'excited', 'sad', 'neutral']
        ambience_types = ['forest', 'ocean', 'rain', 'mountain', 'cafe']

        # Generate training data
        n_train = 1000
        self.train_df = pd.DataFrame({
            'id': range(1, n_train + 1),
            'journal_text': [f"I feel {np.random.choice(states)} after the session" for _ in range(n_train)],
            'ambience_type': np.random.choice(ambience_types, n_train),
            'duration_min': np.random.randint(5, 60, n_train),
            'sleep_hours': np.random.uniform(4, 10, n_train),
            'energy_level': np.random.randint(1, 6, n_train),
            'stress_level': np.random.randint(1, 6, n_train),
            'time_of_day': np.random.choice(['morning', 'afternoon', 'evening', 'night'], n_train),
            'previous_day_mood': np.random.choice(states, n_train),
            'face_emotion_hint': np.random.choice(states, n_train),
            'reflection_quality': np.random.randint(1, 6, n_train),
            'emotional_state': np.random.choice(states, n_train),
            'intensity': np.random.randint(1, 6, n_train)
        })

        # Generate test data
        n_test = 200
        self.test_df = pd.DataFrame({
            'id': range(n_train + 1, n_train + n_test + 1),
            'journal_text': [f"I feel {np.random.choice(states)} after the session" for _ in range(n_test)],
            'ambience_type': np.random.choice(ambience_types, n_test),
            'duration_min': np.random.randint(5, 60, n_test),
            'sleep_hours': np.random.uniform(4, 10, n_test),
            'energy_level': np.random.randint(1, 6, n_test),
            'stress_level': np.random.randint(1, 6, n_test),
            'time_of_day': np.random.choice(['morning', 'afternoon', 'evening', 'night'], n_test),
            'previous_day_mood': np.random.choice(states, n_test),
            'face_emotion_hint': np.random.choice(states, n_test),
            'reflection_quality': np.random.randint(1, 6, n_test),
            'emotional_state': np.random.choice(states, n_test),
            'intensity': np.random.randint(1, 6, n_test)
        })

    def preprocess_data(self):
        """Preprocess the data for training"""
        # Preprocess text
        self.train_df['processed_text'] = self.train_df['journal_text'].apply(self.preprocess_text)
        self.test_df['processed_text'] = self.test_df['journal_text'].apply(self.preprocess_text)

        # Encode categorical variables
        categorical_cols = ['ambience_type', 'time_of_day', 'previous_day_mood', 'face_emotion_hint']
        self.encoders = {}

        for col in categorical_cols:
            self.encoders[col] = LabelEncoder()
            self.train_df[f'{col}_encoded'] = self.encoders[col].fit_transform(self.train_df[col])
            self.test_df[f'{col}_encoded'] = self.encoders[col].transform(self.test_df[col])

        # Handle missing values and enforce numeric types
        numeric_cols = ['duration_min', 'sleep_hours', 'energy_level', 'stress_level', 'reflection_quality']
        for col in numeric_cols:
            self.train_df[col] = pd.to_numeric(self.train_df[col], errors='coerce')
            self.test_df[col] = pd.to_numeric(self.test_df[col], errors='coerce')

            median_val = self.train_df[col].median()
            self.train_df[col] = self.train_df[col].fillna(median_val)
            self.test_df[col] = self.test_df[col].fillna(median_val)

        # Scale numeric features
        self.scaler = StandardScaler()
        self.train_df[numeric_cols] = self.scaler.fit_transform(self.train_df[numeric_cols])
        self.test_df[numeric_cols] = self.scaler.transform(self.test_df[numeric_cols])

    def train_models(self):
        """Train the emotional state and intensity prediction models"""
        # Prepare features for state prediction
        X_text = self.text_vectorizer.fit_transform(self.train_df['processed_text'])
        X_meta = self.train_df[['duration_min', 'sleep_hours', 'energy_level', 'stress_level',
                               'reflection_quality', 'ambience_type_encoded', 'time_of_day_encoded',
                               'previous_day_mood_encoded', 'face_emotion_hint_encoded']].values

        X_state = np.hstack([X_text.toarray(), X_meta])
        y_state = self.state_encoder.fit_transform(self.train_df['emotional_state'])

        # Train state model
        self.state_model.fit(X_state, y_state)
        print("State prediction model trained")

        # Train intensity model
        y_intensity = self.train_df['intensity'].values
        self.intensity_model.fit(X_state, y_intensity)
        print("Intensity prediction model trained")

    def predict_emotional_state(self, text_features, meta_features):
        """Predict emotional state and intensity"""
        # Combine text and metadata features
        X = np.hstack([text_features, meta_features])

        # Predict state
        state_pred = self.state_model.predict(X)
        state_pred_proba = self.state_model.predict_proba(X)
        predicted_state = self.state_encoder.inverse_transform(state_pred)

        # Predict intensity
        intensity_pred = self.intensity_model.predict(X)

        # Calculate confidence and uncertainty
        confidence = np.max(state_pred_proba, axis=1)
        uncertain_flag = (confidence < 0.6).astype(int)

        return predicted_state, intensity_pred, confidence, uncertain_flag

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

    def make_predictions(self):
        """Make predictions on test data"""
        # Prepare test features
        X_text_test = self.text_vectorizer.transform(self.test_df['processed_text'])
        X_meta_test = self.test_df[['duration_min', 'sleep_hours', 'energy_level', 'stress_level',
                                   'reflection_quality', 'ambience_type_encoded', 'time_of_day_encoded',
                                   'previous_day_mood_encoded', 'face_emotion_hint_encoded']].values

        # Make predictions
        predicted_states, predicted_intensities, confidences, uncertain_flags = self.predict_emotional_state(
            X_text_test.toarray(), X_meta_test
        )

        # Make decisions
        what_to_dos = []
        when_to_dos = []
        messages = []

        for i in range(len(self.test_df)):
            what_to_do, when_to_do = self.decide_action(
                predicted_states[i],
                predicted_intensities[i],
                self.test_df.iloc[i]['stress_level'],
                self.test_df.iloc[i]['energy_level'],
                self.test_df.iloc[i]['time_of_day']
            )

            message = self.generate_supportive_message(
                predicted_states[i],
                predicted_intensities[i],
                what_to_do,
                when_to_do,
                confidences[i]
            )

            what_to_dos.append(what_to_do)
            when_to_dos.append(when_to_do)
            messages.append(message)

        # Create predictions dataframe
        predictions_df = pd.DataFrame({
            'id': self.test_df['id'],
            'predicted_state': predicted_states,
            'predicted_intensity': np.round(predicted_intensities, 1),
            'confidence': np.round(confidences, 3),
            'uncertain_flag': uncertain_flags,
            'what_to_do': what_to_dos,
            'when_to_do': when_to_dos,
            'supportive_message': messages
        })

        return predictions_df

    def evaluate_model(self):
        """Evaluate model performance on training data"""
        # Split training data for evaluation
        train_split, val_split = train_test_split(self.train_df, test_size=0.2, random_state=42)

        # Prepare validation features
        X_text_val = self.text_vectorizer.transform(val_split['processed_text'])
        X_meta_val = val_split[['duration_min', 'sleep_hours', 'energy_level', 'stress_level',
                               'reflection_quality', 'ambience_type_encoded', 'time_of_day_encoded',
                               'previous_day_mood_encoded', 'face_emotion_hint_encoded']].values

        X_val = np.hstack([X_text_val.toarray(), X_meta_val])
        y_state_val = self.state_encoder.transform(val_split['emotional_state'])
        y_intensity_val = val_split['intensity'].values

        # Predict on validation set
        state_pred_val = self.state_model.predict(X_val)
        intensity_pred_val = self.intensity_model.predict(X_val)

        # Calculate metrics
        state_accuracy = accuracy_score(y_state_val, state_pred_val)
        intensity_mse = mean_squared_error(y_intensity_val, intensity_pred_val)

        print(f"Validation State Accuracy: {state_accuracy:.3f}")
        print(f"Validation Intensity MSE: {intensity_mse:.3f}")

        return state_accuracy, intensity_mse

def main():
    # Initialize predictor
    predictor = EmotionalStatePredictor()

    # Load data (replace with actual URLs)
    train_url = "https://docs.google.com/spreadsheets/d/1yLDum7yWr3IH0KivluCBEvqHGlfvFW_S/edit?usp=sharing&ouid=107676686611527271344&rtpof=true&sd=true"
    test_url = "https://docs.google.com/spreadsheets/d/1lCvTufEhGgtDJp6b9oYyFXpCZqWPirSX/edit?usp=sharing&ouid=107676686611527271344&rtpof=true&sd=true"

    predictor.load_data(train_url, test_url)

    # Preprocess data
    predictor.preprocess_data()

    # Train models
    predictor.train_models()

    # Evaluate model
    predictor.evaluate_model()

    # Make predictions
    predictions_df = predictor.make_predictions()

    # Save predictions
    predictions_df.to_csv('predictions.csv', index=False)
    print("Predictions saved to predictions.csv")

    # Display sample predictions
    print("\nSample Predictions:")
    print(predictions_df.head())

if __name__ == "__main__":
    main()