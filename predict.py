"""
Prediction Demo Script

This script demonstrates how to use the trained classifier
to predict the architecture type of new technical documents.
"""

import os
from classifier import TechnicalDocumentClassifier
from training_data import get_training_data


def load_or_train_model():
    """Load existing model or train a new one."""
    classifier = TechnicalDocumentClassifier()
    
    if os.path.exists('model.joblib'):
        print("Loading pre-trained model...")
        classifier.load_model('model.joblib')
    else:
        print("No saved model found. Training new model...")
        texts, labels = get_training_data()
        classifier.train(texts, labels)
        classifier.save_model('model.joblib')
    
    return classifier


def predict_document(classifier, document_text):
    """
    Predict and display results for a document.
    
    Args:
        classifier: Trained TechnicalDocumentClassifier
        document_text: Text of the technical document
    """
    print("\n" + "=" * 60)
    print("DOCUMENT ANALYSIS")
    print("=" * 60)
    
    # Show snippet of document
    snippet = document_text[:200] + "..." if len(document_text) > 200 else document_text
    print(f"\nDocument Preview:\n{snippet}")
    print()
    
    # Get prediction
    prediction = classifier.predict(document_text)
    probabilities = classifier.predict_proba(document_text)
    
    # Display results
    print("PREDICTION RESULTS")
    print("-" * 40)
    print(f"\n✓ Predicted Architecture: {prediction}")
    print("\nConfidence Scores:")
    
    # Sort by probability
    sorted_probs = sorted(probabilities.items(), key=lambda x: x[1], reverse=True)
    
    for label, prob in sorted_probs:
        bar = "█" * int(prob * 30) + "░" * (30 - int(prob * 30))
        marker = " ← PREDICTED" if label == prediction else ""
        print(f"  {label:15} [{bar}] {prob:.1%}{marker}")
    
    print()
    return prediction


# Sample documents to test
SAMPLE_DOCUMENTS = {
    "microservices_example": """
    Our e-commerce platform has evolved into a microservices architecture. 
    The product catalog runs as an independent service with its own MongoDB database. 
    The order processing service communicates with the inventory service through 
    RabbitMQ message queues. Each service is containerized using Docker and 
    deployed on Kubernetes. We use Istio as our service mesh for traffic management 
    and mTLS communication. Teams can deploy their services independently without 
    coordinating with other teams. The API Gateway routes external requests to 
    appropriate backend services.
    """,
    
    "restapi_example": """
    The API follows RESTful design principles with resource-oriented endpoints.
    Users can retrieve their profile using GET /api/v2/users/{userId}. Creating 
    new resources uses POST method with JSON payload. We return appropriate HTTP 
    status codes: 200 for success, 201 for created, 400 for bad request, 401 for 
    unauthorized, and 404 when resource is not found. Pagination is implemented 
    using limit and offset query parameters. The API supports content negotiation 
    through Accept headers for JSON and XML responses. Authentication uses 
    OAuth 2.0 with JWT bearer tokens.
    """,
    
    "serverless_example": """
    The application is built on AWS serverless services. User uploads trigger 
    Lambda functions through S3 event notifications. These functions process 
    images, extract metadata, and store results in DynamoDB. API Gateway exposes 
    endpoints that invoke Lambda functions for CRUD operations. We use Step 
    Functions for complex workflows that span multiple Lambda invocations. 
    CloudWatch handles logging and monitoring. The infrastructure is defined 
    using AWS CDK and deployed through CI/CD pipelines. There are no servers 
    to manage and costs scale automatically with usage.
    """,
    
    "mixed_example": """
    Our new project uses cloud-native technologies for building the backend.
    The system handles user authentication, data processing, and reporting.
    We implemented a scalable architecture that can handle millions of requests.
    The deployment uses modern DevOps practices with automated testing and
    continuous integration. The frontend connects to backend services through
    HTTPS endpoints with JSON data exchange.
    """
}


def run_demo():
    """Run the prediction demo with sample documents."""
    print("\n" + "=" * 60)
    print("TECHNICAL DOCUMENT CLASSIFIER - Demo")
    print("=" * 60)
    print("\nThis demo classifies technical documents into:")
    print("  • Microservices - Distributed, independent services")
    print("  • REST API      - RESTful web service design")
    print("  • Serverless    - Cloud functions architecture")
    
    # Load or train model
    classifier = load_or_train_model()
    
    # Test each sample document
    print("\n\n" + "=" * 60)
    print("TESTING SAMPLE DOCUMENTS")
    print("=" * 60)
    
    for name, document in SAMPLE_DOCUMENTS.items():
        print(f"\n\n{'─' * 60}")
        print(f"Testing: {name}")
        print('─' * 60)
        predict_document(classifier, document)
    
    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)


def interactive_mode():
    """Interactive mode for classifying custom documents."""
    print("\n" + "=" * 60)
    print("TECHNICAL DOCUMENT CLASSIFIER - Interactive Mode")
    print("=" * 60)
    print("\nEnter a technical document description to classify.")
    print("Type 'quit' to exit, 'demo' for examples.\n")
    
    classifier = load_or_train_model()
    
    while True:
        print("\n" + "-" * 40)
        print("Enter document text (or 'quit'/'demo'):")
        print("-" * 40)
        
        lines = []
        print("(Enter text, then press Enter twice to submit)")
        
        while True:
            try:
                line = input()
                if line == '':
                    if lines:
                        break
                elif line.lower() == 'quit':
                    print("\nGoodbye!")
                    return
                elif line.lower() == 'demo':
                    run_demo()
                    lines = []
                    break
                else:
                    lines.append(line)
            except EOFError:
                print("\nGoodbye!")
                return
        
        if lines:
            document = ' '.join(lines)
            predict_document(classifier, document)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        interactive_mode()
    else:
        run_demo()

