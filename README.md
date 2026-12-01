# 🩸 Bloo

**Contador de leucócitos manual e assistido por IA.**

O Bloo é uma versão reescrita e ampliada do [cellcounter](https://github.com/dridk/cellcounter)
(dridk), o contador manual de células para hematologia. Ele mantém o que tornava o original
prático (contar pelo teclado, uma tecla por tipo de célula, templates em JSON) e acrescenta um
classificador de leucócitos com redes neurais treinado no
[White Blood Cells Dataset](https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset) do Kaggle.

![Tela de contagem](docs/img/contagem.png)

> ⚠️ **Uso em pesquisa e ensino.** O Bloo é uma ferramenta de apoio e **não é um dispositivo
> médico certificado**. Todo resultado precisa ser validado por um profissional habilitado.

---

## O que mudou em relação ao cellcounter

| | cellcounter (original) | **Bloo** |
|---|---|---|
| Contagem pelo teclado (tecla = +1, Shift+tecla = −1) | ✅ | ✅ |
| Clique = +1, clique direito = −1 | ✅ | ✅ |
| Templates JSON | ✅ | ✅ **mesmo formato** e campos novos opcionais |
| Desfazer (Ctrl+Z) com histórico completo | – | ✅ |
| Valores absolutos (% × leucócitos totais) | multiplicador simples | ✅ com unidade |
| Valores de referência com alerta ▲/▼ | – | ✅ |
| Intervalo de confiança 95 % (Wilson) por célula | – | ✅ |
| Elementos fora do total (ex.: eritroblastos /100 leucócitos) | – | ✅ |
| Salvar e reabrir sessões, salvamento automático | – | ✅ |
| Exportar CSV / JSON / relatório em texto | – | ✅ |
| Observações morfológicas | – | ✅ |
| **Classificação automática por IA** | – | ✅ 5 classes |
| Revisão das predições de baixa confiança antes de contar | – | ✅ |
| Rastreio da origem de cada célula (manual × IA) | – | ✅ |
| Detecção de leucócitos num campo inteiro da lâmina | – | 🧪 experimental |
| CLI para treino, avaliação e predição em lote | – | ✅ |
| Testes automatizados e CI | – | ✅ |

## Instalação

Requer Python ≥ 3.10.

```bash
git clone https://github.com/<seu-usuario>/Bloo.git
cd Bloo
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -e ".[all]"        # interface + IA
# pip install -e ".[gui]"      # só o contador manual (leve, sem PyTorch)
```

> Para usar GPU NVIDIA, instale antes o PyTorch com CUDA seguindo <https://pytorch.org>.
> Em CPU, `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` é bem menor.

## Uso

### 1. Contagem manual

```bash
bloo                                    # abre a interface com o diferencial padrão
bloo gui --template meu_template.json   # outro template
```

| Ação | Atalho |
|---|---|
| Iniciar / parar a contagem | **Enter** |
| +1 célula | tecla do elemento (padrão: **Z X C V B**) ou clique |
| −1 célula | **Shift** + tecla, ou clique direito |
| Desfazer | **Ctrl+Z** |
| Salvar sessão / Exportar | **Ctrl+S** / **Ctrl+E** |
| Painel de IA | **Ctrl+I** |

Os atalhos padrão ficam na fileira de baixo do teclado (ABNT2/QWERTY), como no original. O template
`formule_sanguine_original.json`, com as teclas W X C V B do layout AZERTY, também vem incluído.
Ao atingir o total (100 células, por padrão), a contagem para sozinha, toca um aviso e mostra o
resumo.

### 2. Treinar o classificador

```bash
pip install kaggle                 # e coloque o token em ~/.kaggle/kaggle.json
./scripts/download_dataset.sh      # baixa para data/wbc
bloo dataset-info --data data/wbc  # confere classes e splits

bloo train --data data/wbc --arch efficientnet_b0 --epochs 15 --out models/bloo_wbc.pt
```

O que o treino faz:

- *Transfer learning* a partir do ImageNet (`efficientnet_b0`, `resnet18`, `resnet50`,
  `mobilenet_v3_large`, `convnext_tiny`), com aquecimento de 1 época só na cabeça antes do
  ajuste fino da rede inteira.
- **Amostragem balanceada**, porque basófilos e eosinófilos são raros e a rede tenderia a ignorá-los.
- Aumentos de dados pensados para esfregaço: rotação livre e espelhamentos (células não têm
  orientação) e variação de cor (a coloração muda de laboratório para laboratório).
- *Label smoothing*, AdamW, *cosine LR*, AMP em GPU, *early stopping* pelo **F1 macro** da validação.
- O checkpoint guarda arquitetura, classes, normalização e métricas, então é autossuficiente.

Para um teste rápido em CPU: `bloo train --data data/wbc --limit-per-class 200 --epochs 3 --arch mobilenet_v3_large`.

### 3. Avaliar

```bash
bloo evaluate --model models/bloo_wbc.pt --data data/wbc --out reports/
```

Avalia em todos os splits de teste encontrados (ex.: `Test-A`, `Test-B`), imprime
precisão/recall/F1 por classe e salva `reports/metrics_<split>.json` e a matriz de confusão
`reports/confusion_<split>.png`. `--tta` faz a média com versões espelhadas da imagem.

### 4. Contar com a IA

**Na interface**, aba *IA*:

1. **Carregar modelo…** → `models/bloo_wbc.pt`
2. **Classificar imagens de células…** (ou uma pasta inteira), ou **Analisar campo da lâmina…** 🧪
3. Revise a tabela. Predições abaixo da *confiança mínima* ficam marcadas **⚠ revisar** e só
   entram na contagem depois que alguém confirma ou corrige a classe. Qualquer célula pode ser
   reclassificada ou descartada.
4. **Adicionar à contagem**: as células entram no diferencial, marcadas como origem *IA*, e
   podem ser complementadas com contagem manual.

![Painel de IA](docs/img/ia.png)

**Na linha de comando:**

```bash
# células já recortadas (como as do dataset)
bloo predict pasta_de_celulas/ --model models/bloo_wbc.pt --threshold 0.7 --csv predicoes.csv

# campo inteiro da lâmina (experimental): detecta, recorta e classifica
bloo detect campo.jpg --model models/bloo_wbc.pt --out campo_anotado.png --crops recortes/
```

## Templates

Mesmo formato do cellcounter, com campos opcionais novos:

```json
{
  "title": "Diferencial leucocitário",
  "max_count": 100,
  "concentration": 7.5,
  "unit": "×10³/µL",
  "elements": [
    {"name": "Neutrófilo", "shortcut": "z", "color": "#ff6b33",
     "ml_label": "Neutrophil", "ref_min": 40, "ref_max": 75},
    {"name": "Eritroblasto", "shortcut": "n", "counts_in_total": false}
  ]
}
```

| Campo | Significado |
|---|---|
| `concentration` | contagem total (ex.: leucócitos totais) usada para calcular valores absolutos |
| `unit` | unidade da concentração |
| `ml_label` | classe do modelo que alimenta este elemento (inferida do nome se omitida) |
| `ref_min` / `ref_max` | intervalo de referência em %; fora dele aparece ▲ ou ▼ |
| `counts_in_total` | `false` para contar à parte, sem entrar nos 100 % |
| `description` | texto de ajuda exibido ao passar o mouse |

Templates incluídos (`bloo templates`): **diferencial leucocitário** (5 tipos),
**diferencial completo** (bastonetes, formas imaturas, linfócitos atípicos, blastos,
eritroblastos) e o **original do cellcounter**.

> Os intervalos de referência dos templates são valores típicos para adultos. Ajuste-os aos
> valores do seu laboratório.

## Estrutura do projeto

```
Bloo/
├── src/bloo/
│   ├── cli.py                 # comando `bloo` (gui, train, evaluate, predict, detect, …)
│   ├── core/                  # sem dependências pesadas
│   │   ├── template.py        # templates JSON (compatíveis com o cellcounter)
│   │   ├── session.py         # contagem, desfazer, estatísticas, IC95%, serialização
│   │   └── export.py          # CSV / JSON / relatório texto
│   ├── ml/
│   │   ├── classes.py         # classes de leucócitos e nomes em pt/en/fr
│   │   ├── dataset.py         # descoberta do dataset, splits, transforms
│   │   ├── model.py           # arquiteturas e checkpoints
│   │   ├── train.py           # treino
│   │   ├── metrics.py         # métricas, matriz de confusão, avaliação
│   │   ├── predict.py         # inferência (com TTA opcional)
│   │   └── detect.py          # detecção de leucócitos em campo inteiro (experimental)
│   ├── gui/                   # interface PySide6
│   │   ├── app.py  main_window.py  counter_view.py  ai_panel.py  widgets.py  sound.py
│   └── templates/             # templates incluídos
├── tests/                     # pytest (núcleo, ML ponta a ponta com dados sintéticos, GUI offscreen)
├── scripts/download_dataset.sh
├── data/                      # dataset (não versionado)
├── models/                    # modelos treinados (não versionados)
├── docs/                      # model card e imagens
└── .github/workflows/ci.yml   # lint + testes
```

## Desenvolvimento

```bash
pip install -e ".[dev]"
pytest                      # QT_QPA_PLATFORM=offscreen para rodar a GUI sem tela
ruff check src tests
```

## Créditos e licença

- Interface e conceito de contagem: [cellcounter](https://github.com/dridk/cellcounter), de Sacha Schutz (dridk), licença MIT.
- Dados: [White Blood Cells Dataset](https://www.kaggle.com/datasets/masoudnickparvar/white-blood-cells-dataset)
  (Masoud Nickparvar, Kaggle). Consulte a página do dataset para a licença e as fontes originais
  das imagens e cite-as se publicar resultados.
- Código do Bloo: [MIT](LICENSE).
