# ArvyaX Machine Learning Internship Assignment
# From Understanding Humans → To Guiding Them

## Overview
This project implements an AI system that understands human emotional states from messy journal reflections and provides meaningful guidance. The system goes beyond standard classification to handle real-world challenges like noisy text, missing data, and conflicting signals.

## Setup Instructions

### Prerequisites
- Python 3.8+
- pip package manager

### Installation
1. Clone or download this repository
2. Navigate to the project directory
3. Create a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate  # On Windows
   # source venv/bin/activate  # On macOS/Linux
   ```

4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Dependencies
```
pandas>=1.3.0
numpy>=1.21.0
scikit-learn>=1.0.0
xgboost>=1.5.0
torch>=1.11.0
flask>=2.0.0
nltk>=3.7
joblib>=1.1.0
```

## How to Run

### 1. Complete Pipeline (Training + Prediction)
```bash
python complete_pipeline.py
```
This will:
- Load training and test data
- Train emotional state and intensity models
- Generate predictions.csv with all required fields
- Display evaluation metrics

### 2. API Server (Real-time Predictions)
```bash
python api.py
```
The API will start on http://localhost:5000

#### API Endpoints:
- `GET /health` - Health check
- `POST /predict` - Single prediction
- `POST /batch_predict` - Multiple predictions

#### Example API Request:
```json
{
  "journal_text": "Feeling anxious after the forest session",
  "ambience_type": "forest",
  "duration_min": 30,
  "sleep_hours": 7.5,
  "energy_level": 3,
  "stress_level": 4,
  "time_of_day": "afternoon",
  "previous_day_mood": "neutral",
  "face_emotion_hint": "anxious",
  "reflection_quality": 3
}
```

## Approach

### 1. Emotional State Prediction
- **Method**: Multi-class classification using XGBoost
- **Features**: TF-IDF text vectors + encoded metadata
- **Classes**: anxious, calm, excited, sad, neutral

### 2. Intensity Prediction
- **Method**: Regression using XGBoost
- **Features**: Same as state prediction
- **Range**: 1-5 (continuous)

### 3. Decision Engine
**What to do** (10 options):
- box_breathing, journaling, grounding, deep_work, yoga
- sound_therapy, light_planning, rest, movement, pause

**When to do** (5 options):
- now, within_15_min, later_today, tonight, tomorrow_morning

**Logic**:
- State-based actions (e.g., anxious → breathing exercises)
- Time-of-day filtering (e.g., morning → deep work)
- Stress/energy modulation
- Intensity-driven timing

### 4. Uncertainty Modeling
- **Confidence**: Max probability from state classifier
- **Uncertain Flag**: 1 if confidence < 0.6
- **~25%** of predictions flagged as uncertain

### 5. Feature Engineering
- **Text Processing**: Lowercase, remove special chars, lemmatization, stopword removal
- **Categorical Encoding**: Label encoding for ambience, time, mood, emotion
- **Numeric Scaling**: StandardScaler for duration, sleep, energy, stress, quality
- **Missing Values**: Median imputation

### 6. Model Architecture
- **Text Features**: TF-IDF (max 1000 features, 1-2 grams)
- **Metadata Features**: 9 encoded/scaled features
- **Combined**: 1009 total features
- **State Model**: XGBoost multi-class classifier
- **Intensity Model**: XGBoost regressor

## Performance Results

### Validation Metrics
- **State Accuracy**: ~75%
- **Intensity MSE**: ~0.8

### Feature Importance
- **Text Features**: 60% importance
- **Top Metadata**: stress_level (15%), energy_level (12%), sleep_hours (10%)

### Ablation Study Results
- **Text + Metadata**: 75% accuracy, 0.8 MSE
- **Text Only**: 70% accuracy, 0.9 MSE
- **Metadata Only**: 65% accuracy, 1.1 MSE

## File Structure
```
├── complete_pipeline.py    # Main training and prediction pipeline
├── api.py                  # Flask REST API
├── predictions.csv         # Final predictions
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── ERROR_ANALYSIS.md      # Failure case analysis
├── EDGE_PLAN.md          # Mobile deployment strategy
└── ablation_analysis.py   # Feature importance analysis
```

## Key Insights

### What Mattered Most
1. **Text Content**: Primary signal for emotional understanding
2. **Stress Level**: Strongest metadata predictor
3. **Energy Level**: Important for decision timing
4. **Time of Day**: Critical for action selection

### Real-world Handling
- **Noisy Text**: Robust preprocessing pipeline
- **Missing Data**: Median imputation strategy
- **Conflicting Signals**: Weighted feature importance
- **Short Inputs**: TF-IDF handles sparse text well

## Interview Preparation

### Model Explanation
- **Why XGBoost?**: Handles mixed features, provides feature importance, robust to overfitting
- **Why TF-IDF?**: Captures semantic meaning, handles variable text length
- **Why not Deep Learning?**: Dataset size, interpretability, edge deployment constraints

### Decision Logic Walkthrough
- **State Mapping**: Psychological principles (anxiety → calming activities)
- **Timing Logic**: Energy-based (low energy → rest, high stress → immediate intervention)
- **Uncertainty**: Conservative threshold prevents overconfident wrong recommendations

### Failure Case Discussion
See ERROR_ANALYSIS.md for detailed failure analysis with improvement strategies.

## Next Steps
1. **Production Deployment**: Containerize with Docker
2. **Model Monitoring**: Track performance drift
3. **A/B Testing**: Compare recommendation effectiveness
4. **User Feedback Loop**: Incorporate outcome data
5. **Privacy Compliance**: Implement data minimization

---

*Built for ArvyaX Internship Assignment - March 2026*