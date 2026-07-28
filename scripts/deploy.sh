#!/bin/bash
# Deploy script: build, push to ECR, and update ECS service
# Usage: ./scripts/deploy.sh [environment]

set -euo pipefail

ENVIRONMENT="${1:-dev}"
PROJECT_NAME="mlops-petr4"
AWS_REGION="sa-east-1"
IMAGE_TAG="${ENVIRONMENT}-$(date +%Y%m%d-%H%M%S)"

echo "=========================================="
echo "  MLOps PETR4 — Deploy Pipeline"
echo "  Environment: ${ENVIRONMENT}"
echo "  Tag: ${IMAGE_TAG}"
echo "=========================================="

# Step 1: Get ECR repository URL
echo "[1/5] Getting ECR repository URL..."
ECR_REPO=$(aws ecr describe-repositories \
    --repository-names "${PROJECT_NAME}-${ENVIRONMENT}" \
    --region "${AWS_REGION}" \
    --query 'repositories[0].repositoryUri' \
    --output text)

echo "  ECR: ${ECR_REPO}"

# Step 2: Login to ECR
echo "[2/5] Authenticating with ECR..."
aws ecr get-login-password --region "${AWS_REGION}" | \
    docker login --username AWS --password-stdin "${ECR_REPO%%/*}"

# Step 3: Build Docker image
echo "[3/5] Building Docker image..."
docker build -t "${PROJECT_NAME}:${IMAGE_TAG}" .
docker tag "${PROJECT_NAME}:${IMAGE_TAG}" "${ECR_REPO}:${IMAGE_TAG}"
docker tag "${PROJECT_NAME}:${IMAGE_TAG}" "${ECR_REPO}:latest"

# Step 4: Push to ECR
echo "[4/5] Pushing to ECR..."
docker push "${ECR_REPO}:${IMAGE_TAG}"
docker push "${ECR_REPO}:latest"

# Step 5: Update ECS service (force new deployment)
echo "[5/5] Updating ECS service..."
aws ecs update-service \
    --cluster "${PROJECT_NAME}-${ENVIRONMENT}" \
    --service "${PROJECT_NAME}-${ENVIRONMENT}-api" \
    --force-new-deployment \
    --region "${AWS_REGION}" \
    --query 'service.deployments[0].status' \
    --output text

echo "=========================================="
echo "  Deploy initiated successfully!"
echo "  Image: ${ECR_REPO}:${IMAGE_TAG}"
echo "  Monitor: aws ecs describe-services --cluster ${PROJECT_NAME}-${ENVIRONMENT} --services ${PROJECT_NAME}-${ENVIRONMENT}-api --region ${AWS_REGION}"
echo "=========================================="
