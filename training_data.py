"""
Training dataset for technical document classification.
Contains sample technical descriptions for three architecture patterns:
- Microservices
- REST API
- Serverless
"""

# Sample training documents for each category
training_documents = [
    # ============== MICROSERVICES ARCHITECTURE ==============
    {
        "text": """Our system is decomposed into multiple independent services, each responsible 
        for a specific business capability. The user service handles authentication and user 
        profiles, while the order service manages the shopping cart and checkout process. 
        Each service has its own database and can be deployed independently. Services 
        communicate through message queues and event-driven architecture. We use Docker 
        containers for isolation and Kubernetes for orchestration.""",
        "label": "Microservices"
    },
    {
        "text": """The application follows a distributed architecture where each component 
        runs as a separate service. The payment processing module is completely decoupled 
        from the inventory management system. We implemented service discovery using Consul 
        and load balancing with Nginx. Each microservice can scale horizontally based on 
        demand. Inter-service communication happens through gRPC and Apache Kafka.""",
        "label": "Microservices"
    },
    {
        "text": """We broke down the monolithic application into smaller, loosely coupled 
        services. The catalog service, recommendation engine, and notification service 
        each run in their own container. Circuit breakers prevent cascading failures 
        between services. Each team owns and maintains their specific microservice 
        independently. We use an API gateway to route requests to appropriate services.""",
        "label": "Microservices"
    },
    {
        "text": """The platform consists of several autonomous services that communicate 
        asynchronously. The billing service publishes events that the analytics service 
        consumes. Each service maintains its own data store following the database-per-service 
        pattern. We implement eventual consistency across services using saga patterns. 
        Docker Swarm manages our container deployment.""",
        "label": "Microservices"
    },
    {
        "text": """Our e-commerce platform uses a microservices-based architecture. The product 
        catalog, shopping cart, user authentication, and payment processing are all separate 
        services. We use RabbitMQ for asynchronous messaging between services. Each service 
        is developed by a dedicated team and can be updated without affecting others. 
        Kubernetes handles auto-scaling and self-healing of containers.""",
        "label": "Microservices"
    },
    {
        "text": """The system architecture separates concerns into distinct bounded contexts. 
        Each domain service is independently deployable and has clear ownership. We use 
        service mesh with Istio for traffic management and observability. The inventory 
        service and shipping service communicate through event sourcing. Container 
        orchestration ensures high availability of each microservice.""",
        "label": "Microservices"
    },
    {
        "text": """We migrated from a monolith to a distributed microservices architecture. 
        The customer service, order management, and fulfillment are now separate services. 
        Each service exposes its functionality through well-defined interfaces. We use 
        Prometheus and Grafana for monitoring individual service health. The API gateway 
        provides a unified entry point for all client requests.""",
        "label": "Microservices"
    },
    {
        "text": """Our banking application uses domain-driven design with microservices. 
        Account management, transaction processing, and fraud detection run independently. 
        Services are containerized and deployed on AWS ECS. We implement the strangler 
        pattern for gradual migration. Each microservice has its own CI/CD pipeline and 
        can be released independently.""",
        "label": "Microservices"
    },
    
    # ============== REST API DESIGN ==============
    {
        "text": """The application exposes a RESTful API with standard HTTP methods. 
        GET requests retrieve resources, POST creates new entries, PUT updates existing 
        data, and DELETE removes records. Each endpoint follows REST conventions with 
        proper status codes. We use JSON for request and response payloads. The API 
        is versioned through URL paths like /api/v1/users.""",
        "label": "REST API"
    },
    {
        "text": """Our web service follows REST architectural principles. Resources are 
        identified by URIs and manipulated through standard HTTP verbs. The /products 
        endpoint supports CRUD operations with appropriate HTTP methods. We implement 
        HATEOAS to provide navigation links in responses. Authentication uses OAuth 2.0 
        with Bearer tokens in the Authorization header.""",
        "label": "REST API"
    },
    {
        "text": """The API design follows RESTful best practices with resource-oriented URLs. 
        We use HTTP status codes like 200 OK, 201 Created, 404 Not Found, and 500 Internal 
        Server Error. Pagination is handled through query parameters like page and limit. 
        The API documentation is generated using Swagger/OpenAPI specification. Rate 
        limiting protects against abuse with 429 Too Many Requests responses.""",
        "label": "REST API"
    },
    {
        "text": """We designed a REST API for the mobile application backend. Endpoints 
        like /api/users/{id} return user profiles in JSON format. The PUT method updates 
        user information while PATCH allows partial updates. We use ETags for caching 
        and conditional requests. Cross-origin requests are handled with proper CORS 
        headers configuration.""",
        "label": "REST API"
    },
    {
        "text": """The system provides a RESTful interface for third-party integrations. 
        Resources are stateless and each request contains all necessary information. 
        We follow the Richardson Maturity Model at level 3 with hypermedia controls. 
        API keys authenticate external applications. Response formats support both 
        JSON and XML through content negotiation using Accept headers.""",
        "label": "REST API"
    },
    {
        "text": """Our content management system exposes a REST API for content operations. 
        The /articles endpoint handles GET for listing, POST for creation, and supports 
        filtering through query strings. We implement proper error responses with 
        detailed messages and error codes. The API uses JWT tokens for authentication 
        and supports refresh token rotation.""",
        "label": "REST API"
    },
    {
        "text": """The API follows REST conventions with clean URL structure. Collection 
        endpoints return paginated results with metadata. Individual resources are 
        accessed via /resource/{id} pattern. We use HTTP method overriding for clients 
        that don't support all verbs. Response compression with gzip reduces payload 
        sizes. All endpoints are documented with OpenAPI 3.0 specification.""",
        "label": "REST API"
    },
    {
        "text": """We built a REST API using Express.js with Node.js backend. Routes 
        are organized by resource type following RESTful patterns. The /orders endpoint 
        supports all CRUD operations with proper HTTP methods. Request validation 
        middleware ensures data integrity. API versioning is handled through custom 
        headers. We use Postman for API testing and documentation.""",
        "label": "REST API"
    },
    
    # ============== SERVERLESS ARCHITECTURE ==============
    {
        "text": """The application is built entirely on AWS Lambda functions. Each function 
        handles a specific task and scales automatically based on incoming requests. 
        We use API Gateway to trigger Lambda functions through HTTP endpoints. DynamoDB 
        serves as the database with on-demand capacity. There are no servers to manage 
        and we only pay for actual compute time used.""",
        "label": "Serverless"
    },
    {
        "text": """Our architecture leverages serverless computing with Azure Functions. 
        Event triggers invoke functions when files are uploaded to blob storage. The 
        functions are stateless and ephemeral, spinning up on demand. We use Cosmos DB 
        for data persistence. Cold start latency is minimized with premium plan. 
        Monthly costs are based purely on execution count and duration.""",
        "label": "Serverless"
    },
    {
        "text": """The backend runs on Google Cloud Functions triggered by Pub/Sub events. 
        Each function performs a single responsibility and terminates after completion. 
        Firebase handles authentication and real-time database needs. We use Cloud 
        Storage for file uploads with automatic function triggers. The infrastructure 
        scales to zero when not in use, eliminating idle costs.""",
        "label": "Serverless"
    },
    {
        "text": """We implemented a serverless data pipeline using AWS Step Functions. 
        Lambda functions process incoming data, transform it, and load into S3. 
        CloudWatch Events schedule nightly batch processing jobs. SNS notifications 
        alert the team of any processing failures. The entire infrastructure is 
        defined as code using AWS SAM templates. No EC2 instances are required.""",
        "label": "Serverless"
    },
    {
        "text": """The image processing service uses AWS Lambda with S3 triggers. 
        When users upload images, a Lambda function automatically resizes and 
        optimizes them. We use Lambda layers for shared dependencies. The function 
        timeout is set to 15 minutes for large files. API Gateway provides the 
        upload endpoint with Lambda proxy integration. Costs scale with usage.""",
        "label": "Serverless"
    },
    {
        "text": """Our chatbot backend is serverless using AWS Lex and Lambda. 
        Natural language processing happens in Lambda functions that integrate 
        with external APIs. DynamoDB stores conversation context between turns. 
        The solution handles traffic spikes during peak hours automatically. 
        We use CloudFormation for infrastructure as code deployment. No server 
        maintenance is required.""",
        "label": "Serverless"
    },
    {
        "text": """The notification system uses serverless architecture with Firebase 
        Cloud Functions. Push notifications are sent through functions triggered by 
        Firestore document changes. Functions scale based on user activity patterns. 
        We integrated Twilio for SMS through serverless webhooks. The pay-per-use 
        model significantly reduced our infrastructure costs. No capacity planning 
        is needed as it auto-scales.""",
        "label": "Serverless"
    },
    {
        "text": """We built an event-driven serverless application using AWS EventBridge. 
        Lambda functions react to events from various sources including SQS queues. 
        The architecture is fully managed with no infrastructure provisioning. 
        Cognito handles user authentication with Lambda authorizers. We use X-Ray 
        for distributed tracing across functions. Functions are versioned and 
        deployed using Serverless Framework.""",
        "label": "Serverless"
    },
]

# Additional test documents for validation
test_documents = [
    {
        "text": """The platform breaks functionality into small, independently deployable 
        services. Each service owns its data and communicates through message brokers. 
        Container orchestration manages service lifecycle and scaling.""",
        "label": "Microservices"
    },
    {
        "text": """We expose endpoints following HTTP standards with proper verbs and 
        status codes. Resources are accessed via clean URLs and responses include 
        hypermedia links for discoverability.""",
        "label": "REST API"
    },
    {
        "text": """The application runs on Lambda functions triggered by API Gateway. 
        There are no servers to provision and costs are based on execution time. 
        The infrastructure auto-scales based on demand.""",
        "label": "Serverless"
    },
]


def get_training_data():
    """Return training texts and labels as separate lists."""
    texts = [doc["text"] for doc in training_documents]
    labels = [doc["label"] for doc in training_documents]
    return texts, labels


def get_test_data():
    """Return test texts and labels as separate lists."""
    texts = [doc["text"] for doc in test_documents]
    labels = [doc["label"] for doc in test_documents]
    return texts, labels


if __name__ == "__main__":
    texts, labels = get_training_data()
    print(f"Training dataset: {len(texts)} documents")
    print(f"Labels: {set(labels)}")
    print(f"Distribution: {[(l, labels.count(l)) for l in set(labels)]}")

