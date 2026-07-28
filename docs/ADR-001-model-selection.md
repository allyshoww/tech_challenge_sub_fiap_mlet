# ADR-001: Seleção do Modelo de Predição

**Status**: Accepted  
**Data**: 2026-07-27

## Contexto

Precisamos de um modelo preditivo para prever o preço de fechamento diário da ação ITUB4.SA (Itaú Unibanco) na B3.

## Opções Avaliadas

### Opção A: ARIMA
- **Prós**: Simples, interpretável, rápido
- **Contras**: Assume linearidade, não captura sazonalidade complexa

### Opção B: Prophet (Meta)
- **Prós**: Captura sazonalidade (diária, semanal, anual), detecta changepoints, intervalos de confiança automáticos, interpretável
- **Contras**: Menos flexível para padrões muito não-lineares

### Opção C: LSTM
- **Prós**: Captura dependências de longo prazo e não-linearidades
- **Contras**: Requer GPU, difícil de interpretar, mais complexo de deployar

## Decisão

**Prophet como modelo principal + ARIMA como baseline.**

## Justificativa

1. Prophet é citado explicitamente no enunciado como opção válida
2. Captura sazonalidades automaticamente (importante para ações bancárias)
3. Fornece intervalos de confiança (útil para decisão de investimento)
4. Serialização simples (JSON), sem dependência de GPU
5. Interpretável — decomposição em tendência + sazonalidade + feriados
6. ARIMA como baseline valida a escolha

## Consequências

- Modelo leve, rápido de treinar (~2s vs minutos para LSTM)
- Serialização em JSON (portável, versionável)
- Não requer GPU no deploy (reduz custo de infra)
