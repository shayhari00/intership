import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import xgboost as xgb

# Load data
train_df = pd.read_csv('training_data.csv')

# Basic preprocessing
train_df['processed_text'] = train_df['journal_text'].fillna('')
vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1,2))
X_text = vectorizer.fit_transform(train_df['processed_text']).toarray()

categorical_cols = ['ambience_type','time_of_day','previous_day_mood','face_emotion_hint']
encoders = {}
for col in categorical_cols:
    encoders[col] = LabelEncoder()
    train_df[f'{col}_encoded'] = encoders[col].fit_transform(train_df[col].fillna('missing'))

numeric_cols = ['duration_min','sleep_hours','energy_level','stress_level','reflection_quality']
for col in numeric_cols:
    train_df[col] = pd.to_numeric(train_df[col], errors='coerce').fillna(train_df[col].median())

scaler = StandardScaler()
train_df[numeric_cols] = scaler.fit_transform(train_df[numeric_cols])

# Feature sets
X_meta = train_df[numeric_cols + [f'{c}_encoded' for c in categorical_cols]].values

# Model targets
state_encoder = LabelEncoder()
y_state = state_encoder.fit_transform(train_df['emotional_state'])
y_intensity = train_df['intensity'].values

# Train-test split
X_text_train, X_text_val, X_meta_train, X_meta_val, y_state_train, y_state_val, y_intensity_train, y_intensity_val = train_test_split(
    X_text, X_meta, y_state, y_intensity, test_size=0.2, random_state=42)

# Text-only model
model_text = xgb.XGBClassifier(objective='multi:softmax', num_class=len(state_encoder.classes_), random_state=42)
model_text.fit(X_text_train, y_state_train)
pred_state_text = model_text.predict(X_text_val)
acc_text = accuracy_score(y_state_val, pred_state_text)

# Text+meta model
X_combo_train = np.hstack([X_text_train, X_meta_train])
X_combo_val = np.hstack([X_text_val, X_meta_val])
model_combo = xgb.XGBClassifier(objective='multi:softmax', num_class=len(state_encoder.classes_), random_state=42)
model_combo.fit(X_combo_train, y_state_train)
pred_state_combo = model_combo.predict(X_combo_val)
acc_combo = accuracy_score(y_state_val, pred_state_combo)

print(f'Text-only State Accuracy: {acc_text:.4f}')
print(f'Text+Metadata State Accuracy: {acc_combo:.4f}')

# Intensive regression ablation vs text+meta
model_int_text = xgb.XGBRegressor(random_state=42)
model_int_text.fit(X_text_train, y_intensity_train)
pred_int_text = model_int_text.predict(X_text_val)
mse_text = mean_squared_error(y_intensity_val, pred_int_text)

model_int_combo = xgb.XGBRegressor(random_state=42)
model_int_combo.fit(X_combo_train, y_intensity_train)
pred_int_combo = model_int_combo.predict(X_combo_val)
mse_combo = mean_squared_error(y_intensity_val, pred_int_combo)

print(f'Text-only Intensity MSE: {mse_text:.4f}')
print(f'Text+Metadata Intensity MSE: {mse_combo:.4f}')
