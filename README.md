# Detecção de Fraudes em Cartões de Crédito

Projeto de Machine Learning desenvolvido com o objetivo de identificar transações fraudulentas em operações com cartões de crédito, utilizando técnicas de análise de dados, classificação e avaliação de modelos preditivos.

## Objetivo

Desenvolver modelos capazes de identificar transações fraudulentas em uma base de dados altamente desbalanceada, buscando aumentar a identificação de fraudes e compreender o equilíbrio entre precisão e recall.

## Dataset

Foi utilizado o conjunto de dados `creditcard.csv`, disponibilizado publicamente pelo TensorFlow.

A base contém informações de transações financeiras, incluindo variáveis anonimizadas, valor da transação (`Amount`) e a classificação (`Class`).

A variável `Class` indica:
- `0`: Transação legítima.
- `1`: Transação fraudulenta.

Uma das principais características do conjunto de dados é o forte desbalanceamento entre as classes, com uma quantidade muito pequena de transações fraudulentas.

## Tecnologias e bibliotecas

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- XGBoost
- Imbalanced-learn
- SHAP

## Etapas do projeto

1. **Exploração dos dados:** análise inicial da base e identificação do desbalanceamento entre as classes.
2. **Preparação dos dados:** transformação logarítmica da variável `Amount`, separação entre treino e teste e padronização das características.
3. **Treinamento:** implementação de Regressão Logística, Random Forest e XGBoost.
4. **Avaliação:** utilização de métricas como Precision, Recall, F1-score, ROC AUC e curvas Precision-Recall.
5. **Otimização:** aplicação de GridSearchCV e experimentação com diferentes limiares de classificação.
6. **Interpretabilidade:** análise da importância das variáveis e utilização de SHAP.

## Resultados

Preencher após a execução final do notebook.

| Modelo | Precision (fraudes) | Recall (fraudes) | F1-score (fraudes) |
|---|---:|---:|---:|
| Regressão Logística | - | - | - |
| Random Forest | - | - | - |
| XGBoost | - | - | - |
| XGBoost otimizado | - | - | - |

## Considerações finais

O projeto explora os desafios de classificação em conjuntos de dados desbalanceados, demonstrando a importância da escolha das métricas de avaliação, do tratamento dos dados e do ajuste dos modelos para a identificação de transações fraudulentas.

Também são exploradas técnicas de interpretabilidade para compreender melhor as decisões realizadas pelos modelos.
