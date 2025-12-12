"""
Technical Document Classifier

A simple machine learning model that classifies technical documents into:
- Microservices architecture
- REST API design
- Serverless solution

Uses TF-IDF for text vectorization and Naive Bayes for classification.
"""

import re
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

from training_data import get_training_data, get_test_data


class TechnicalDocumentClassifier:
    """
    A text classifier for technical architecture documents.
    
    Classifies documents into three categories:
    - Microservices: Distributed, independent services architecture
    - REST API: RESTful web service design patterns
    - Serverless: Cloud functions and managed services architecture
    """
    
    def __init__(self):
        """Initialize the classifier with a TF-IDF + Naive Bayes pipeline."""
        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                lowercase=True,
                stop_words='english',
                ngram_range=(1, 2),  # Use unigrams and bigrams
                max_features=1000,
                min_df=1,
                max_df=0.95
            )),
            ('classifier', MultinomialNB(alpha=0.1))
        ])
        self.is_trained = False
        self.classes = ['Microservices', 'REST API', 'Serverless']
    
    def preprocess_text(self, text):
        """
        Clean and preprocess the input text.
        
        Args:
            text: Raw input text
            
        Returns:
            Cleaned text string
        """
        # Convert to lowercase
        text = text.lower()
        
        # Remove special characters but keep spaces
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text
    
    def train(self, texts, labels):
        """
        Train the classifier on the provided documents.
        
        Args:
            texts: List of document texts
            labels: List of corresponding labels
        """
        # Preprocess all texts
        processed_texts = [self.preprocess_text(t) for t in texts]
        
        # Train the pipeline
        self.pipeline.fit(processed_texts, labels)
        self.is_trained = True
        
        print(f"✓ Model trained on {len(texts)} documents")
        print(f"✓ Classes: {self.classes}")
    
    def predict(self, text):
        """
        Predict the architecture type for a given document.
        
        Args:
            text: The technical document text
            
        Returns:
            Predicted label (Microservices, REST API, or Serverless)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        processed_text = self.preprocess_text(text)
        prediction = self.pipeline.predict([processed_text])[0]
        return prediction
    
    def predict_proba(self, text):
        """
        Get prediction probabilities for all classes.
        
        Args:
            text: The technical document text
            
        Returns:
            Dictionary mapping class labels to probabilities
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        processed_text = self.preprocess_text(text)
        probabilities = self.pipeline.predict_proba([processed_text])[0]
        classes = self.pipeline.classes_
        
        return {cls: float(prob) for cls, prob in zip(classes, probabilities)}
    
    def evaluate(self, texts, labels):
        """
        Evaluate the model on test data.
        
        Args:
            texts: List of test document texts
            labels: List of true labels
            
        Returns:
            Dictionary with evaluation metrics
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        processed_texts = [self.preprocess_text(t) for t in texts]
        predictions = self.pipeline.predict(processed_texts)
        
        # Calculate accuracy
        accuracy = sum(p == l for p, l in zip(predictions, labels)) / len(labels)
        
        # Get detailed report
        report = classification_report(labels, predictions, output_dict=True)
        
        return {
            'accuracy': accuracy,
            'predictions': predictions.tolist(),
            'report': report
        }
    
    def cross_validate(self, texts, labels, cv=3):
        """
        Perform cross-validation on the training data.
        
        Args:
            texts: List of document texts
            labels: List of labels
            cv: Number of cross-validation folds
            
        Returns:
            Cross-validation scores
        """
        processed_texts = [self.preprocess_text(t) for t in texts]
        scores = cross_val_score(self.pipeline, processed_texts, labels, cv=cv)
        return scores
    
    def save_model(self, filepath='model.joblib'):
        """Save the trained model to a file."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        joblib.dump(self.pipeline, filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath='model.joblib'):
        """Load a trained model from a file."""
        self.pipeline = joblib.load(filepath)
        self.is_trained = True
        print(f"✓ Model loaded from {filepath}")
    
    def get_important_features(self, top_n=10):
        """
        Get the most important features (words) for each class.
        
        Args:
            top_n: Number of top features to return per class
            
        Returns:
            Dictionary mapping class labels to their top features
        """
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        # Get feature names and coefficients
        vectorizer = self.pipeline.named_steps['tfidf']
        classifier = self.pipeline.named_steps['classifier']
        
        feature_names = vectorizer.get_feature_names_out()
        
        important_features = {}
        
        for i, class_label in enumerate(classifier.classes_):
            # Get log probabilities for this class
            log_probs = classifier.feature_log_prob_[i]
            
            # Get indices of top features
            top_indices = np.argsort(log_probs)[-top_n:][::-1]
            
            # Get feature names
            important_features[class_label] = [
                feature_names[idx] for idx in top_indices
            ]
        
        return important_features


def train_and_evaluate():
    """Train the model and show evaluation results."""
    print("=" * 60)
    print("TECHNICAL DOCUMENT CLASSIFIER - Training")
    print("=" * 60)
    print()
    
    # Get training data
    train_texts, train_labels = get_training_data()
    test_texts, test_labels = get_test_data()
    
    # Create and train classifier
    classifier = TechnicalDocumentClassifier()
    
    # Cross-validation
    print("Performing cross-validation...")
    cv_scores = classifier.cross_validate(train_texts, train_labels, cv=3)
    print(f"Cross-validation scores: {cv_scores}")
    print(f"Mean CV accuracy: {cv_scores.mean():.2%}")
    print()
    
    # Train on full training data
    print("Training on full dataset...")
    classifier.train(train_texts, train_labels)
    print()
    
    # Evaluate on test data
    print("Evaluating on test data...")
    results = classifier.evaluate(test_texts, test_labels)
    print(f"Test accuracy: {results['accuracy']:.2%}")
    print()
    
    # Show predictions
    print("Test Predictions:")
    print("-" * 40)
    for i, (text, true_label, pred) in enumerate(
        zip(test_texts, test_labels, results['predictions'])
    ):
        status = "✓" if true_label == pred else "✗"
        print(f"{status} True: {true_label:15} | Predicted: {pred}")
    print()
    
    # Show important features
    print("Most Important Features per Class:")
    print("-" * 40)
    features = classifier.get_important_features(top_n=8)
    for class_label, words in features.items():
        print(f"\n{class_label}:")
        print(f"  {', '.join(words)}")
    print()
    
    # Save the model
    classifier.save_model('model.joblib')
    
    return classifier


if __name__ == "__main__":
    train_and_evaluate()

