# EDGE_PLAN.md

## Objective
Design on-device, mobile-friendly deployment for the ArvyaX emotional guidance system.

## Constraints for edge deployment
- Model size: <50MB models
- Latency: <100ms per inference (CPU)
- Memory: <512MB runtime
- Privacy: offline processing so all text and context remain locally stored

## Model Choice
- XGBoost (compact binary tree models; easy to serialize with `pickle`/`joblib`)
- TF-IDF + feature scaler pre-processing done on device

## Mobile implementation plan
1. Convert preprocessing code to native mobile logic (Kotlin/Swift/React Native)
2. Use `onnx` conversion if needed for cross-platform support
3. Save metadata encoding maps and tokenizer in small JSON files
4. Use integer quantization for XGBoost model (if supported by the library)

## Offline workflow
1. User enters short reflection + context values.
2. Local pipeline preprocesses text and metadata.
3. Local model classifies emotional state and intensity.
4. Decision engine returns what-do/when-do recommendations + supportive message.
5. Cache results and sync analytics (if opted-in) when network available.

## Robustness strategies
- Short text fallback: use `metadata-only` predictions
- Missing input: default values + uncertain recommendations
- Conflicting signals: infer with uncertainty flag and ask for follow-up

## Performance trade-offs
- Accept small accuracy loss (1-2%) for quantized model to meet size + power
- Use feature pruning: top 300 TF-IDF tokens for on-device
- Optionally reduce tree depth in XGBoost for faster inference
