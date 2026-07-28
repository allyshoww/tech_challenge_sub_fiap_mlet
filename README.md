# MLOps ITUB4 — Stock Price Prediction

> Pipeline MLOps completo para previsão de cotação de fechamento ITUB4.SA utilizando **Prophet** com baseline ARIMA, deploy em AWS ECS Fargate.

**Projeto acadêmico** — MBA FIAP Machine Learning Engineering (Prova Substitutiva Fase 5)

---

## Sumário

- [Quick Start](#quick-start)
- [Arquitetura MLOps](#arquitetura-mlops)
- [Componentes](#componentes)
- [Modelo](#modelo)
- [API](#api)
- [Deploy](#deploy)
- [Monitoramento](#monitoramento)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Decisões Técnicas](#decisões-técnicas)

---

## Quick Start

```bash
# 1. Clone o repositório
git clone https://github.com/<seu-usuario>/mlops-itub4.git
cd mlops-itub4

# 2. Criar virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/macOS

# 3. Instalar dependências
pip install -e ".[dev]"

# 4. Configurar variáveis de ambiente
cp .env.example .env

# 5. Treinar o modelo
python -m scripts.train --ticker ITUB4.SA --period 5y --epochs 100

# 6. Iniciar API localmente
uvicorn src.api.main:app --reload --port 8000

# 7. Testar
curl http://localhost:8000/api/v1/health
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "ITUB4.SA", "days_ahead": 5}'
```

---

## Arquitetura MLOps

```
┌──────────────────────────────────────────────────────────────────────┐
│                        MLOps Pipeline                                  │
├──────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  ┌─────────────┐     ┌──────────────┐     ┌─────────────────────┐   │
│  │  yfinance   │────▶│   Feature    │────▶│   Model Training    │   │
│  │  (Coleta)   │     │  Engineering │     │  (Prophet + ARIMA)  │   │
│  └─────────────┘     └──────────────┘     └─────────────────────┘   │
│                                                     │                  │
│                                                     ▼                  │
│  ┌─────────────┐     ┌──────────────┐     ┌─────────────────────┐   │
│  │  CloudWatch │◀────│   FastAPI    │◀────│    Serialização     │   │
│  │  (Logs +    │     │   (API)      │     │  (.keras + scaler)  │   │
│  │   Alarms)   │     └──────────────┘     └─────────────────────┘   │
│  └─────────────┘            │                                         │
│                              ▼                                         │
│  ┌─────────────┐     ┌──────────────┐                                │
│  │   Drift     │◀────│  Monitoring  │                                │
│  │  Detection  │     │  (KS-test)   │                                │
│  └─────────────┘     └──────────────┘                                │
│                                                                        │
├──────────────────────────────────────────────────────────────────────┤
│  Infraestrutura: Docker → ECR → ECS Fargate → ALB → CloudWatch       │
│  IaC: Terraform | Região: sa-east-1                                   │
└──────────────────────────────────────────────────────────────────────┘
```

### Fluxo de Deploy

```
Code Push → Docker Build → ECR Push → ECS Update → ALB Health Check → Live
```

---

## Componentes

| Módulo | Arquivo | Descrição |
|--------|---------|-----------|
| **Coleta** | `src/data/collector.py` | Download de dados históricos via yfinance |
| **Features** | `src/features/engineering.py` | Indicadores técnicos (MA, EMA, RSI, MACD, Bollinger), normalização MinMax |
| **Prophet** | `src/models/lstm_model.py` | Modelo Prophet (sazonalidade, tendência, changepoints) |
| **ARIMA** | `src/models/arima_model.py` | Baseline ARIMA com grid search para melhor (p,d,q) |
| **Avaliação** | `src/models/evaluate.py` | Métricas: RMSE, MAE, MAPE, R² + comparação entre modelos |
| **API** | `src/api/` | FastAPI com rate limiting, CORS, structured logging |
| **Service** | `src/api/service.py` | Orquestra pipeline de predição/treino |
| **Monitoramento** | `src/monitoring/drift.py` | Drift detection via KS-test + degradação de performance |
| **Infra** | `infra/` | Terraform: VPC, ALB, ECS Fargate, ECR, CloudWatch |

---

## Modelo

### Algoritmo Principal: Prophet

| Parâmetro | Valor |
|-----------|-------|
| daily_seasonality | True |
| weekly_seasonality | True |
| yearly_seasonality | True |
| changepoint_prior_scale | 0.05 |
| seasonality_prior_scale | 10 |
| interval_width | 0.95 (intervalo de confiança) |

### Baseline: ARIMA

- Order padrão: (5, 1, 0)
- Grid search automático para melhor AIC
- Usado para validar que o LSTM supera abordagem estatística

### Métricas de Avaliação

| Métrica | Descrição |
|---------|-----------|
| RMSE | Root Mean Squared Error — penaliza erros grandes |
| MAE | Mean Absolute Error — erro médio absoluto |
| MAPE | Mean Absolute Percentage Error — erro percentual |
| R² | Coeficiente de determinação — qualidade do ajuste |

### Feature Engineering

- **Moving Averages**: MA(7), MA(21), MA(50)
- **EMA**: EMA(12), EMA(26)
- **MACD**: MACD + Signal Line
- **RSI**: Relative Strength Index (14 períodos)
- **Bollinger Bands**: Upper/Lower (20 períodos, 2σ)
- **Volume MA**: Média móvel de volume (7 dias)
- **Volatilidade**: Rolling std de retornos (20 dias)

---

## API

### Endpoints

| Método | Path | Descrição |
|--------|------|-----------|
| `GET` | `/api/v1/health` | Health check do serviço |
| `POST` | `/api/v1/predict` | Gerar previsão de preço |
| `GET` | `/api/v1/model/info` | Status e metadata do modelo |
| `POST` | `/api/v1/model/retrain` | Retreinar modelo com dados frescos |
| `GET` | `/api/v1/monitoring/drift` | Status de drift detection |

### Exemplos de Uso

**Previsão de preço:**
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{"ticker": "ITUB4.SA", "days_ahead": 5}'
```

**Resposta:**
```json
{
  "ticker": "ITUB4.SA",
  "predictions": [32.45, 32.67, 32.89, 33.12, 33.05],
  "dates": ["2026-07-28", "2026-07-29", "2026-07-30", "2026-07-31", "2026-08-01"],
  "model_used": "lstm",
  "confidence_metrics": {"rmse": 0.85, "mae": 0.62, "mape": 0.019, "r2": 0.94}
}
```

**Retreinar modelo:**
```bash
curl -X POST http://localhost:8000/api/v1/model/retrain \
  -H "Content-Type: application/json" \
  -d '{"ticker": "ITUB4.SA", "period": "5y", "epochs": 100}'
```

### Documentação Interativa

- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

## Deploy

### Local (Docker)

```bash
# Build e run
docker-compose up --build

# Ou manualmente
docker build -t mlops-itub4:latest .
docker run -p 8000:8000 -v ./models:/app/models mlops-itub4:latest
```

### AWS (Terraform + ECS Fargate)

```bash
# 1. Provisionar infraestrutura
cd infra
terraform init
terraform plan
terraform apply

# 2. Build, push e deploy
./scripts/deploy.sh dev
```

### Infraestrutura AWS

| Recurso | Propósito |
|---------|-----------|
| ECR | Registry de imagens Docker com scan de vulnerabilidades |
| ECS Fargate | Execução serverless de containers |
| ALB | Load balancer com health checks |
| CloudWatch Logs | Logs estruturados do container |
| CloudWatch Alarms | Alertas de CPU/memória > 80% |
| VPC | Rede isolada com subnets públicas |

---

## Monitoramento

### Estratégia

1. **Health Check**: Endpoint `/health` verificado pelo ALB a cada 30s
2. **Logging Estruturado**: structlog com JSON para CloudWatch
3. **Drift Detection**: KS-test compara distribuição de predições vs treino
4. **Performance Tracking**: Monitora degradação de RMSE vs baseline
5. **CloudWatch Alarms**: CPU e memória do container
6. **Retrain Trigger**: Recomendação automática quando drift > threshold

### Quando Retreinar

O sistema recomenda retreinamento quando:
- KS-test detecta drift (p-value < 0.05)
- RMSE atual > 1.5x RMSE do treinamento
- Mais de 30 predições acumuladas no buffer de monitoramento

---

## Estrutura do Projeto

```
mlops-itub4/
├── src/
│   ├── data/
│   │   └── collector.py          # Coleta yfinance
│   ├── features/
│   │   └── engineering.py        # Indicadores técnicos + normalização
│   ├── models/
│   │   ├── lstm_model.py         # Modelo Prophet (séries temporais)
│   │   ├── arima_model.py        # Baseline ARIMA
│   │   └── evaluate.py           # Métricas e comparação
│   ├── api/
│   │   ├── main.py               # FastAPI app + middleware
│   │   ├── schemas.py            # Pydantic v2 models
│   │   ├── routes.py             # Endpoints
│   │   └── service.py            # Service layer (orquestração)
│   └── monitoring/
│       └── drift.py              # Drift detection (KS-test)
├── scripts/
│   ├── train.py                  # Pipeline de treinamento
│   └── deploy.sh                 # Script de deploy AWS
├── infra/
│   ├── main.tf                   # VPC + ECR + ECS + ALB + CloudWatch
│   ├── variables.tf              # Variáveis com validação
│   └── outputs.tf                # URLs e ARNs de saída
├── tests/
│   ├── test_api.py               # Testes da API
│   └── test_models.py            # Testes dos modelos
├── models/                        # Artefatos serializados (gitignored)
├── data/                          # Dados brutos (gitignored)
├── notebooks/
│   └── exploration.ipynb         # EDA exploratória
├── Dockerfile                     # Multi-stage, non-root, healthcheck
├── docker-compose.yml             # Orquestração local
├── pyproject.toml                 # Dependências + tooling config
├── .gitignore                     # Python, Terraform, modelos, dados
└── .env.example                   # Template de variáveis
```

---

## Decisões Técnicas

### Por que Prophet?

| Critério | ARIMA | Prophet | LSTM |
|----------|-------|---------|------|
| Captura sazonalidade | ⚠️ | ✅ | ✅ |
| Fácil de interpretar | ✅ | ✅ | ❌ |
| Não requer GPU | ✅ | ✅ | ❌ |
| Intervalos de confiança | ❌ | ✅ | ❌ |
| Lida com feriados | ❌ | ✅ | ❌ |
| Detecta changepoints | ❌ | ✅ | ⚠️ |

**Decisão**: Prophet como modelo principal (captura sazonalidades e tendências automaticamente, fornece intervalos de confiança) + ARIMA como baseline para comparação.

### Por que ECS Fargate?

- **Serverless**: Sem gerenciar EC2 instances
- **Custo**: Paga apenas pelo tempo de execução
- **Escalabilidade**: Auto-scaling baseado em métricas
- **Segurança**: Isolamento por task, IAM roles por container

### Stack Completo

| Camada | Tecnologia | Justificativa |
|--------|-----------|---------------|
| Runtime | Python 3.12 | Última versão estável, type hints nativos |
| ML Framework | Prophet (Meta) | Séries temporais com sazonalidade |
| API | FastAPI | Async, auto-docs, Pydantic validation |
| Dados | yfinance | API gratuita, dados B3 disponíveis |
| Container | Docker | Reprodutibilidade, isolamento |
| IaC | Terraform | Declarativo, state management, multi-cloud |
| Cloud | AWS (sa-east-1) | Região Brasil, serviços managed |
| Monitoring | CloudWatch + drift detection | Observabilidade completa |

---

## Licença

Projeto acadêmico — MBA FIAP Machine Learning Engineering.
Uso exclusivo para fins educacionais.
