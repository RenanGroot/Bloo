# data/

Os dados **não** são versionados no git (veja `.gitignore`).

Baixe o [White Blood Cells Dataset](https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset):

```bash
./scripts/download_dataset.sh        # -> data/wbc
```

ou baixe o `.zip` manualmente pelo site do Kaggle e extraia em `data/wbc/`.

O Bloo descobre a estrutura sozinho: qualquer pasta cujo nome corresponda a uma
classe (Basophil, Eosinophil, Lymphocyte, Monocyte, Neutrophil — em qualquer
caixa, plural, português ou francês) é tratada como pasta de classe, e o
*split* vem da pasta-mãe (`Train`, `Val`, `Test-A`, `Test-B`, …). Sem pasta de
validação, 15 % do treino é separado de forma estratificada.

```
data/wbc/
├── Train/
│   ├── Basophil/  ├── Eosinophil/  ├── Lymphocyte/  ├── Monocyte/  └── Neutrophil/
├── Test-A/
│   └── ...
└── Test-B/
    └── ...
```

Confira a distribuição com `bloo dataset-info --data data/wbc`.
