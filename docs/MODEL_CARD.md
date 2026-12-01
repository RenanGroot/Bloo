# Model card: classificador de leucócitos do Bloo

## Finalidade

Classificar **imagens de um único leucócito** (recortes centrados na célula, coloração do tipo
Romanowsky) em 5 classes: basófilo, eosinófilo, linfócito, monócito e neutrófilo. O uso
pretendido é apoiar a contagem diferencial em pesquisa e ensino, sempre com revisão humana.

## Fora do escopo

- Diagnóstico sem revisão por profissional habilitado.
- Células imaturas ou anormais (blastos, bastonetes, mielócitos, linfócitos atípicos,
  plasmócitos, células de Sézary…): o modelo **não conhece** essas classes e vai atribuí-las a
  uma das 5 classes conhecidas, às vezes com confiança alta. Use o template *diferencial
  completo* e conte essas células manualmente.
- Medula óssea, líquidos cavitários e colorações diferentes das do treino.

## Dados

[White Blood Cells Dataset](https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset)
no Kaggle, com uma pasta por classe e splits de treino e teste. Rode
`bloo dataset-info --data data/wbc` para ver a distribuição exata da sua cópia. O conjunto é
**desbalanceado**: basófilos e eosinófilos são raros, como no sangue. Por isso o treino usa
amostragem balanceada e o modelo é selecionado pelo **F1 macro**, não pela acurácia.

## Treino

Ver `src/bloo/ml/train.py` e a seção *Treinar o classificador* do README. Os hiperparâmetros
ficam salvos no próprio checkpoint (`config`).

## Avaliação

Preencha esta seção com a saída de `bloo evaluate` do seu modelo:

| Split | Acurácia | F1 macro | Observações |
|---|---|---|---|
| Test-A | | | |
| Test-B | | | |

Inclua também as matrizes de confusão (`reports/confusion_*.png`). Confusões comuns em
modelos desse tipo: monócito × linfócito grande, e eosinófilo × neutrófilo quando a
granulação é pouco corada.

## Limitações e riscos

- **Mudança de domínio**: microscópio, câmera, coloração e espessura do esfregaço diferentes
  das do treino reduzem a acurácia. Valide o modelo com lâminas do seu laboratório antes de usar.
- **Calibração**: a confiança (softmax) não é uma probabilidade calibrada. O limiar de revisão
  (padrão 0,70) deve ser ajustado num conjunto de validação local.
- **Detecção em campo inteiro** (`bloo detect`) é heurística, baseada em cor. Pode perder
  células sobrepostas ou mal coradas e contar artefatos.
