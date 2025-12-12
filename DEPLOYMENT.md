# Deployment Guide

## Overview

This guide covers deploying the Ava Telecom Churn Prediction system in various environments.

## Local Deployment

### Prerequisites
- Python 3.8+
- pip or conda

### Installation Steps

1. **Clone the repository**
```bash
git clone https://github.com/aiMahdiX/ava-telecom-churn.git
cd ava-telecom-churn
```

2. **Run setup script**

On Linux/macOS:
```bash
bash setup.sh
```

On Windows:
```bash
setup.bat
```

3. **Place data**
```bash
mkdir data
# Copy train.csv and test.csv to data/ directory
```

4. **Run pipeline**
```bash
python main.py --data-dir data --output-dir output
```

## Docker Deployment

### Build Docker Image

```bash
docker build -t ava-telecom:latest .
```

### Run Docker Container

Basic run:
```bash
docker run -v $(pwd)/data:/app/data -v $(pwd)/output:/app/output ava-telecom
```

With custom parameters:
```bash
docker run \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/output:/app/output \
  ava-telecom \
  --data-dir data \
  --output-dir output \
  --cv-folds 10
```

### Push to Docker Hub

```bash
docker tag ava-telecom:latest aiMahdiX/ava-telecom:latest
docker push aiMahdiX/ava-telecom:latest
```

## Cloud Deployment

### AWS EC2

1. **Launch EC2 instance**
   - Use Ubuntu 20.04 LTS AMI
   - t2.xlarge or larger

2. **Install dependencies**
```bash
sudo apt-get update
sudo apt-get install -y python3.10 python3-pip git
```

3. **Clone and run**
```bash
git clone <repo-url>
cd ava-telecom-churn
pip install -r requirements.txt
python main.py
```

### Google Cloud Run (Docker)

```bash
# Build and push image
gcloud builds submit --tag gcr.io/PROJECT_ID/ava-telecom

# Deploy
gcloud run deploy ava-telecom \
  --image gcr.io/PROJECT_ID/ava-telecom \
  --platform managed \
  --region us-central1 \
  --memory 4Gi
```

### Heroku

```bash
heroku login
heroku create ava-telecom-churn
heroku config:set BUILDPACK_URL=https://github.com/heroku/heroku-buildpack-python

git push heroku main
```

## Kubernetes Deployment

### Create Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: ava-telecom-churn
spec:
  replicas: 3
  selector:
    matchLabels:
      app: ava-telecom
  template:
    metadata:
      labels:
        app: ava-telecom
    spec:
      containers:
      - name: ava-telecom
        image: youruser/ava-telecom:latest
        resources:
          limits:
            cpu: "2"
            memory: "4Gi"
          requests:
            cpu: "1"
            memory: "2Gi"
        volumeMounts:
        - name: data
          mountPath: /app/data
        - name: output
          mountPath: /app/output
      volumes:
      - name: data
        persistentVolumeClaim:
          claimName: data-pvc
      - name: output
        persistentVolumeClaim:
          claimName: output-pvc
```

Deploy:
```bash
kubectl apply -f deployment.yaml
```

## GitHub Actions CI/CD

The project includes GitHub Actions workflows for:

1. **Testing** (`.github/workflows/tests.yml`)
   - Runs on Python 3.8-3.11
   - Executes test suite
   - Reports coverage

2. **Docker Build** (`.github/workflows/docker.yml`)
   - Builds Docker image
   - Pushes to Docker Hub
   - Triggered on main branch pushes

### Setup GitHub Secrets

For Docker build workflow, add these secrets:
- `DOCKER_USERNAME`: Your Docker Hub username
- `DOCKER_PASSWORD`: Your Docker Hub password/token

## Performance Tuning

### Memory Optimization

For limited memory environments:
```python
engineer = FeatureEngineer(
    text_max_features=2000,  # Reduce from 5000
    svd_components=20        # Reduce from 50
)
```

### Parallel Processing

Enable parallel processing:
```bash
python main.py --cv-folds 10  # Increases parallelization
```

## Monitoring

### Logging

Check logs:
```bash
# Local
tail -f churn_prediction.log

# Docker
docker logs <container-id>

# Kubernetes
kubectl logs <pod-name>
```

### Health Checks

Test deployment:
```bash
# Quick test with subset
python -c "from src.data_loader import DataLoader; print('OK')"
```

## Scaling

### Horizontal Scaling (Kubernetes/Docker Swarm)

```bash
# Scale replicas
kubectl scale deployment ava-telecom-churn --replicas=5
```

### Vertical Scaling

Increase resources in deployment configuration:
```yaml
resources:
  limits:
    cpu: "4"
    memory: "8Gi"
```

## Troubleshooting

### Out of Memory

Increase available memory:
```bash
docker run -m 8g <image>
```

### File Not Found

Verify data directory structure:
```bash
ls -la data/
# Should contain: train.csv test.csv
```

### Import Errors

Reinstall dependencies:
```bash
pip install --upgrade --force-reinstall -r requirements.txt
```

## Backup and Recovery

### Backup Models

```bash
# Backup trained models
cp output/model.pkl backups/model_$(date +%Y%m%d_%H%M%S).pkl

# Backup results
cp -r output/ backups/results_$(date +%Y%m%d_%H%M%S)/
```

### Version Control

Always version models with data timestamp:
```bash
mv output/model.pkl output/model_v$(date +%Y%m%d).pkl
```

## Security Considerations

1. **Data Security**
   - Use environment variables for sensitive paths
   - Encrypt data at rest
   - Use VPN/SSH for data transfer

2. **Container Security**
   - Use official base images
   - Run with least privileges
   - Scan images for vulnerabilities

3. **Access Control**
   - Use IAM roles for cloud deployments
   - Implement API authentication
   - Restrict model access

## Support

For deployment issues:
1. Check logs
2. Review this guide
3. Open GitHub issue
4. Contact team
