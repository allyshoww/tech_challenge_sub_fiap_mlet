# ADR-002: Estratégia de Deploy MLOps

**Status**: Accepted  
**Data**: 2026-07-27  
**Autor**: Allyson

## Contexto

O modelo treinado precisa ser disponibilizado via API REST em ambiente de produção, com capacidade de monitoramento, retreinamento e rollback.

## Opções Avaliadas

### Opção A: Lambda + API Gateway
- **Prós**: Serverless puro, custo zero em idle, auto-scaling
- **Contras**: Cold start (TensorFlow é pesado), limite de 10GB package, timeout 15min

### Opção B: ECS Fargate + ALB
- **Prós**: Container sempre quente, sem cold start, suporta dependências pesadas, health checks nativos
- **Contras**: Custo mínimo mesmo sem tráfego, precisa configurar scaling

### Opção C: EC2 + Docker
- **Prós**: Controle total, pode usar GPU
- **Contras**: Gerenciamento de instância, patches, scaling manual

## Decisão

**ECS Fargate + Application Load Balancer**

## Justificativa

1. TensorFlow + modelo LSTM = imagem Docker ~1.5GB — inviável para Lambda
2. Fargate elimina gerenciamento de infraestrutura (vs EC2)
3. ALB fornece health checks, distribuição de carga e endpoint estável
4. Container Insights + CloudWatch Logs dão observabilidade completa
5. Custo aceitável para demonstração acadêmica (pode desligar desired_count=0)

## Estratégia MLOps Completa

```
┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐
│  Train   │───▶│ Serialize│───▶│  Docker  │───▶│  Deploy  │
│  (Local) │    │ (.keras) │    │  Build   │    │  (ECS)   │
└──────────┘    └──────────┘    └──────────┘    └──────────┘
                                                      │
┌──────────┐    ┌──────────┐    ┌──────────┐         │
│  Alert   │◀───│  Drift   │◀───│ Monitor  │◀────────┘
│(Retrain) │    │Detection │    │(CloudWatch│
└──────────┘    └──────────┘    └──────────┘
```

## Pipeline de Deploy

1. `scripts/train.py` → treina modelo localmente
2. `docker build` → empacota app + modelo em imagem
3. `docker push` → envia para ECR (scan de vulnerabilidades automático)
4. `ecs update-service` → força novo deployment
5. ALB health check → verifica `/api/v1/health`
6. CloudWatch → monitora logs e métricas

## Monitoramento

| Camada | Ferramenta | O que monitora |
|--------|-----------|----------------|
| Infra | CloudWatch Alarms | CPU > 80%, Memory > 80% |
| App | Structured Logs | Requests, latência, erros |
| ML | Drift Detection | KS-test, degradação de RMSE |
| Health | ALB Health Check | Disponibilidade do serviço |

## Consequências

- Necessidade de conta AWS com permissões para ECR, ECS, VPC, ALB, IAM
- Custo estimado: ~$15-25/mês (Fargate 0.5 vCPU, 1GB RAM, ALB)
- Terraform state precisa ser gerenciado (S3 backend recomendado)
- Rollback via ECS revision anterior (automático se health check falha)
