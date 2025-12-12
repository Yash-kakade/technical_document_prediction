# Technical Document Classifier

A simple machine learning model that reads technical documents and predicts whether they describe:

- **Microservices Architecture** - Distributed, independently deployable services
- **REST API Design** - RESTful web service patterns with HTTP methods
- **Serverless Solution** - Cloud functions and managed services

## Project Structure

```
basic ml/
├── requirements.txt      # Python dependencies
├── training_data.py      # Training dataset with sample documents
├── classifier.py         # Main classifier model (TF-IDF + Naive Bayes)
├── predict.py            # Prediction demo and interactive mode
├── model.joblib          # Saved trained model (generated after training)
└── README.md             # This file
```

## Setup

1. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Train the Model

Train the classifier and see evaluation metrics:

```bash
python classifier.py
```

This will:
- Perform cross-validation on the training data
- Train the model on all training documents
- Evaluate on test documents
- Display important features per class
- Save the model to `model.joblib`

### Run Predictions Demo

Test the model with sample documents:

```bash
python predict.py
```

### Interactive Mode

Classify your own documents interactively:

```bash
python predict.py --interactive
```

## How It Works

### 1. Text Preprocessing
- Convert text to lowercase
- Remove special characters
- Normalize whitespace

### 2. Feature Extraction (TF-IDF)
- Convert text to numerical features using Term Frequency-Inverse Document Frequency
- Uses unigrams and bigrams (single words and word pairs)
- Maximum 1000 features
- Removes common English stop words

### 3. Classification (Naive Bayes)
- Multinomial Naive Bayes classifier
- Fast training and prediction
- Good for text classification with limited data

## Example Output

```
PREDICTION RESULTS
----------------------------------------

✓ Predicted Architecture: Microservices

Confidence Scores:
  Microservices   [████████████████████████░░░░░░] 82.3% ← PREDICTED
  Serverless      [████░░░░░░░░░░░░░░░░░░░░░░░░░░] 12.1%
  REST API        [██░░░░░░░░░░░░░░░░░░░░░░░░░░░░]  5.6%
```

## Key Terms by Architecture Type

The model learns to recognize these characteristic terms:

| Microservices | REST API | Serverless |
|---------------|----------|------------|
| service, services | endpoint, endpoints | lambda, function |
| container, docker | GET, POST, PUT | trigger, event |
| kubernetes, orchestration | HTTP, status codes | AWS, cloud |
| message queue, kafka | JSON, API | DynamoDB, S3 |
| independent, decoupled | REST, RESTful | serverless, scale |

## Extending the Model

### Adding More Training Data

Edit `training_data.py` to add more sample documents:

```python
training_documents = [
    {
        "text": "Your technical document description here...",
        "label": "Microservices"  # or "REST API" or "Serverless"
    },
    # ... more documents
]
```

### Using the Classifier in Your Code

```python
from classifier import TechnicalDocumentClassifier
from training_data import get_training_data

# Create and train
classifier = TechnicalDocumentClassifier()
texts, labels = get_training_data()
classifier.train(texts, labels)

# Make predictions
document = "Your technical document text here..."
prediction = classifier.predict(document)
probabilities = classifier.predict_proba(document)

print(f"Predicted: {prediction}")
print(f"Confidence: {probabilities}")

# Save for later use
classifier.save_model('my_model.joblib')

# Load a saved model
classifier.load_model('my_model.joblib')
```

## Model Performance

With the provided training data (24 documents, 8 per class):
- Cross-validation accuracy: ~90-100%
- Test accuracy: ~100% on held-out samples

Note: Performance may vary with real-world documents. Add more diverse training data for better generalization.

## Dependencies

- **scikit-learn**: Machine learning algorithms and preprocessing
- **pandas**: Data manipulation (optional, for future extensions)
- **numpy**: Numerical operations
- **joblib**: Model serialization

