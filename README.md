# Detecção de Fraude em Cartão de Crédito

Projeto prático desenvolvido para o desafio da DIO sobre detecção de fraudes em transações reais de cartão de crédito, com foco em dados altamente desbalanceados, escolha de métricas adequadas e explicabilidade do modelo.

## 1. O Problema e o Desbalanceamento

A base de dados utilizada (`creditcard.csv`, carregada diretamente via URL no notebook) contém transações reais onde a coluna `Class` indica `0` para transações normais e `1` para fraudes. As variáveis `V1` a `V28` foram anonimizadas via PCA, mantendo apenas `Time` e `Amount` em suas escalas originais.

Na exploração inicial, foi constatado um desbalanceamento extremo:
- **Transações normais (`0`):** 99,83% (`0.998273`)
- **Fraudes (`1`):** 0,17% (`0.001727`)

Por causa disso, **a acurácia engana**: um modelo que simplesmente respondesse "não é fraude" para tudo teria 99,83% de acurácia, mas não detectaria nenhuma fraude. Por isso, a avaliação foi focada na classe `1` (fraude) usando:
- **Recall:** quantas fraudes reais o modelo conseguiu capturar.
- **Precisão:** quantas das transações marcadas como fraude realmente eram fraude.
- **F1-Score:** o equilíbrio entre precisão e recall.

## 2. Preparação dos Dados

Para preparar os dados antes do treinamento:
- **Transformação do valor (`Amount_log`):** aplicada a função `np.log1p` na coluna `Amount` para reduzir o impacto de valores extremos, removendo a coluna `Amount` original.
- **Divisão Treino/Teste:** separação com `train_test_split` usando `test_size=0.3`, `random_state=42` e `stratify=Y` para manter a proporção de 0,17% de fraudes tanto no treino quanto no teste (85.443 amostras no teste, sendo 148 fraudes).
- **Padronização:** aplicação do `StandardScaler` dentro de um `Pipeline` nos modelos lineares (Regressão Logística).

## 3. Comparação entre os Modelos (Classe `1` - Fraude)

| Modelo | Precisão | Recall | F1-Score | Observações |
| :--- | :---: | :---: | :---: | :--- |
| **Regressão Logística (Pipeline)** | 0.86 | 0.62 | 0.72 | Baseline (ROC AUC: 0.9566 \| Avg Precision: 0.7095) |
| **Random Forest (`balanced`)** | 0.84 | 0.76 | 0.80 | `n_estimators=50`, `max_depth=10` |
| **XGBoost (`scale_pos_weight`)** | 0.89 | 0.78 | 0.83 | Melhor equilíbrio geral antes do ajuste |
| **XGBoost + GridSearchCV** | 0.34 | 0.85 | 0.49 | Otimizado para `recall` (`max_depth=3`, `n_estimators=50`) |
| **XGBoost (Grid) + Limiar 0.3** | 0.20 | 0.85 | 0.32 | Matriz de confusão: 126 fraudes detectadas, 22 perdidas |
| **Regressão Logística + SMOTE** | 0.06 | 0.87 | 0.12 | Oversampling na base de treino |
| **Random Forest + Undersampling** | 0.07 | 0.86 | 0.12 | Undersampling 1:1 na base de treino |

## 4. Limiar de Decisão e Explicabilidade (SHAP)

- **Limiar de decisão (`0.3`):** Ao reduzir o limiar de `0.5` para `0.3` no melhor XGBoost do `GridSearchCV`, o modelo manteve o **Recall em 0.85** (detectando **126 das 148 fraudes** no teste e deixando passar apenas 22), ao custo de aumentar os falsos positivos (508 transações normais marcadas como fraude, reduzindo a precisão para `0.20`).
- **Importância das variáveis e SHAP:** Foram gerados o gráfico das 15 variáveis mais importantes do XGBoost e o gráfico `beeswarm` com `shap.TreeExplainer` em uma amostra de 1.000 transações de teste, permitindo visualizar quais variáveis mais pesaram para empurrar cada previsão na direção de fraude ou transação normal.

## 5. Evoluções e Diferenças em Relação ao Caminho Base

Além do pipeline principal com Regressão Logística, Random Forest, XGBoost, `GridSearchCV`, ajuste de limiar e `SHAP`, este projeto também testou técnicas de reamostragem:
- **Oversampling com SMOTE** integrado em um `ImbPipeline` com `StandardScaler` e Regressão Logística.
- **Undersampling** (balanceamento 1:1 entre fraudes e transações normais no treino) aplicado ao Random Forest.

## Tecnologias e bibliotecas

- Python

- Pandas

- NumPy

- Matplotlib

- Scikit-learn

- XGBoost

- Imbalanced-learn

- SHAP

## Considerações finais

O projeto explora os desafios de classificação em conjuntos de dados desbalanceados, demonstrando a importância da escolha das métricas de avaliação, do tratamento dos dados e do ajuste dos modelos para a identificação de transações fraudulentas.

Também são exploradas técnicas de interpretabilidade para compreender melhor as decisões realizadas pelos modelos.

Os testes mostraram que, embora SMOTE e Undersampling tenham elevado o Recall para `0.87` e `0.86`, eles derrubaram drasticamente a Precisão (`0.06` e `0.07`), confirmando que o `XGBoost` com `scale_pos_weight` entregou o melhor equilíbrio prático entre capturar fraudes e evitar falsos alarmes.
