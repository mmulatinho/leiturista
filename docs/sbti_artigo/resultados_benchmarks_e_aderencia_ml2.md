# Resultados Consolidados (Benchmarks UFPR-AMR vs. Neoenergia) e Análise de Aderência à Proposta de Pesquisa ML2 (Grupo 2 - Vision)

**Data de Elaboração:** 2026-11-24  
**Localização:** `docs/sbti_artigo/resultados_benchmarks_e_aderencia_ml2.md`  
**Autores/Contexto:** Disciplina Projeto 4 (DADOS) & Proposta de Pesquisa Machine Learning 2 (Cesar School)

---

## PARTE 1: Resultados Experimentais e Comparativos dos Datasets

Esta seção consolida os resultados quantitativos obtidos ao longo do desenvolvimento da ferramenta **Leiturista**, comparando o dataset público de bancada (**UFPR-AMR / Copel**) com o lote operacional de campo (**Neoenergia**).

### 1.1 Caracterização dos Datasets

| Dimensão | Dataset Acadêmico (UFPR-AMR / Copel) | Dataset de Campo (Neoenergia) |
|---|---|---|
| **Tipo de Imagem** | Recortes fechados de bancada/laboratório (display/odômetro isolado). | Fotos abertas de campo (360×480), sob sol, sombra, sujeira, reflexo, ângulo e carcaça completa. |
| **Volume Total** | 2.000 imagens (1.400 treino / 300 validação / 300 teste). | 11.474 fotos operacionais (7.265 com nota `NA` de leitura regular). |
| **Anotações** | Rótulo estrito do display (exato de 5 dígitos). | Leitura registrada em planilha (`BaseExtracao`) + catálogo de 61 notas de ocorrência. |
| **Localização de Visor** | **Não é gargalo** (imagens já são o recorte do display). | **Principal gargalo da operação** (menos de 21% com visor localizável sem detector especializado). |

---

### 1.1.1 Datasets Auxiliares Mapeados e Disponíveis no Repositório

Além dos dois conjuntos principais, o repositório possui datasets adicionais mapeados em `docs/origem_dos_dados.md`:
* **`Praekelt/ElectricityMeterReadings1o4`** (165 fotos de campo reais da África do Sul / Helm): Usado para inspeção qualitativa de robustez a ruído e ângulos inclinados.
* **`goodcoffee/Meter_Reading`** (3.004 arquivos / 1.500 imagens + pares VQA, licença Apache-2.0): Imagens de displays com anotações de leitura.
* **`henrik-dra/energy-meter`** (168 imagens) e **`utilitimetersai`** (medidores LCD e mecânicos): Bases auxiliares para teste de generalização.
* **`Copel-AMR` (12.500 fotos de campo)**: Totalmente mapeado em `docs/copel_amr.md` com suas 2.500 fotos ilegíveis, porém com restrição legal pendente de termo institucional assinado.

---

### 1.2 Benchmark de Reconhecimento OCR (Tarefa 1)

As métricas utilizadas para avaliação de leitura foram:
* **`exact-match`**: Percentual de imagens com a leitura 100% idêntica ao gabarito.
* **`digit-acc`**: Macro-média por imagem da acurácia por dígito, alinhando a predição da direita para a esquerda (`pred.rjust(len(label))[-len(label):]`, conforme `src/leiturista/eval.py`).

#### A. Avaliação no Teste Controlado (UFPR-AMR / Copel — $n = 300$ recortes de teste)
| Modelo | Configuração / Tipo | Exact Match | Digit Accuracy | Observações Técnicas |
|---|---|:---:|:---:|---|
| **PP-OCRv6_tiny_rec** | Off-the-shelf (1.1M params, ONNX) | **35,7%** | **84,6%** | Decodificação CTC nativa, sem espaços; melhor baseline pronto. |
| **TrOCR-small-printed** | Off-the-shelf (62M params, PyTorch) | 25,3% | 77,6% | Métrica limpa (removendo espaços do beam search). Crua pontua 16,0% / 64,2%. |
| **CRNN (esqueleto acadêmico)** | Treinado do zero no UFPR-AMR | **87,3%** | `n/d` | Alta fidelidade no domínio fechado de bancada (`crnn_bn128_mix500_cur30.pt`), mas generalização nula em campo sem fine-tune. |

#### B. Avaliação no Teste de Campo (Neoenergia `neoenergia_amr_v2` — $n = 376$ recortes de teste)
| Modelo | Exact Match | Digit Accuracy | Comportamento e Diagnóstico |
|---|:---:|:---:|---|
| **CRNN Baseline (`crnn_lote_ft.pt`)** | 39,9% | `n/d` | Treinado na versão 1 do dataset (1.087 recortes do Lab 2). |
| **CRNN Novo (`crnn_dist_v2_ft.pt`)** | **52,1%** | **81,9%** | Inicializado de `crnn_bn128_mix500_cur30.pt` e treinado na v2 (1.479 recortes) com data augmentation + âncora UFPR. Ganho estatisticamente significante vs. v1 (McNemar $p < 0,001$). Preserva 50,0% exact na âncora UFPR. |
| **TrOCR Fine-tunado (3 épocas)** | 16,8% | `n/d` | **Overfitting em leitura parcial:** mesmo modelo de 62M params (~246 MB em `float32`) para 745 amostras; `eval_loss` caiu (2,00 $\to$ 1,76) mas `exact_match` piorou (0,148 $\to$ 0,131). |

> **Achado Científico Chave:** Modelos compactos com perdas CTC (CRNN/PP-OCR) apresentaram resiliência muito superior a modelos autoregressivos baseados em Transformers (TrOCR) sob regime de escassez de dados supervisionados de campo.

---

### 1.3 O Gargalo de Detecção e Localização de Visor (Neoenergia)

No lote real da distribuidora (7.265 fotos `NA`), a detecção do visor provou ser o gargalo limitante do pipeline:

| Configuração de Detecção | Recortes Aceitos | Taxa de Localização | Sem Crop (Visor não achado) |
|---|:---:|:---:|:---:|
| **Baseline (PP-OCRv5 det padrão)** | 1.087 | 14,9% | 6.172 (85,1%) |
| **Detector de Visor Especializado (`DET2` - União)** | **1.479** | **20,4%** | 5.773 (79,6%) |
| **Ganho Líquido** | **+392 recortes (+36,0%)** | **+5,5 p.p.** | Redução direta de imagens descartadas |

#### Diagnóstico Fino do Gargalo (Estudo de 50 Casos Manuais - `docs/2026-10-01_gargalo_amarelo_e_plano_visor.md`)
Uma auditoria visual detalhada em 50 fotos de campo comprovou que o detector genérico de texto tinha **recall de apenas ~50% no visor** (25 erros em 50 imagens):
* **9 fotos (36% dos erros):** Falha por baixo contraste no LCD de 7 segmentos, reflexos solares ou névoa na carcaça plástica.
* **8 fotos (32% dos erros):** Caixas espúrias gigantes (geradas pelo algoritmo de unclip do DBNet) cobrindo regiões inteiras do medidor.
* **6 fotos (24% dos erros):** O detector identificou apenas textos na placa metrológica/carcaça (ex.: 220V, 60Hz, Inmetro, serial) e ignorou completamente o visor digital.
* **4 fotos (8% dos erros):** Sem medidor na foto ou medidor obstruído atrás de grades (teto teórico realista de localização: ~90%).

#### Divisão de Dados com Respeito à Dimensão Temporal
A partição de `neoenergia_amr_v2` seguiu estritamente a ordem cronológica dos 4 lotes operacionais (`LOTE_SPLIT`), evitando vazamento temporal (data leakage):
* **Treino:** 745 recortes (lotes iniciais)
* **Validação:** 358 recortes (lote 210526)
* **Teste:** 376 recortes (lote 030726)

---

### 1.4 Impacto na Triagem Operacional de Negócio (Semáforo de Campo)

Avaliação extrapolada para a população de **13.669 registros históricos** (regras determinísticas sem imagem + amostra de 500 fotografias de campo com Intervalo de Confiança de Wilson a 95%, conforme `docs/2026-10-08_cena_det_e_retest_amarelo.md`):

| Configuração do Pipeline | 🟢 Verde (Aprovação Auto) | 🟡 Amarelo (Revisão Manual) | 🔴 Vermelho (Rejeição / Erro) | Latência Média / Foto |
|---|:---:|:---:|:---:|:---:|
| **1. Baseline (Det Padrão + PP-OCR)** | 5,4% | 88,7% | 5,8% | 4,76 s |
| **2. Det Visor Fine-tunado Isolado (0.2/0.2)** | 6,9% | 76,6% | 16,5% | 0,91 s |
| **3. Det Visor Isolado + Classificador de Cena** | 6,9% | 75,3% | 17,8% | `n/d` |
| **4. União (Det Padrão + Visor-ft `DET2`) + PP-OCR** | 5,4% | 90,0% | 4,6% | 4,60 s |
| **5. Otimizado DirectML (GPU) + Heurística Serial/Ocorrências** | Elevação qualitativa* | Redução* | Filtro consistente* | ~1,5 s a 2,0 s |

*\*Nota Operacional e Limite da Triagem:*
1. **Falsos Vermelhos no Detector Isolado (Linha 2):** A queda do Amarelo (`88,7% -> 76,6%`) ocorreu às custas de elevar o Vermelho (`5,8% -> 16,5%`), pois o detector isolado não localizou caixas em **134/500 fotos** (quando apenas **28/500** realmente não continham medidor). Na **União (`DET2`, Linha 4)**, os falsos vermelhos desaparecem (`4,6%`), mas a seleção de candidatos volta a confundir serial/placa com visor (`90,0%` Amarelo, `4,60 s`).
2. **Ocorrências de Impedimento (Linha 5):** Com o módulo `src/leiturista/ocorrencias.py` (2026-11-17), fotografias de impedimento (ex.: `I100 - Casa Fechada`, `B100 - Medidor Retirado`) onde não há visor deixam de ser classificadas como falha/vermelho e passam a ser **Verde (Evidência Consistente)**, pois a ausência de medição comprova o impedimento relatado pelo leiturista (ainda sem reexecução do benchmark completo de 500 fotos).

---

### 1.5 Contexto Operacional, Volume e Decisão de Negócio

Conforme mapeado no documento de imersão de negócio (`docs/imersao_entendimento_objetivos_completo.md`):
* **Volume Operacional Real:** A distribuidora recebe mensalmente entre **50.000 e 70.000 fotografias** de evidência geradas quando o dispositivo de campo acusa **crítica de valor** (consumo fora da faixa esperada para o consumidor).
* **Capacidade de Atendimento Humano:** Uma equipe de apenas **6 analistas/validadores** é responsável por inspecionar manualmente todo esse volume, gerando sobrecarga severa, horas extras recorrentes e risco de decisões apressadas.
* **Ponto de Injeção no Fluxo:** A ferramenta opera antes da consolidação no faturamento (sistema SAP). A meta prioritária não é substituir o analista, mas filtrar os casos óbvios e consistentes (auto-aprovação) e direcionar a capacidade especializada estritamente para os casos que representam risco ou incerteza real.
* **Política da Nota NA sem Foto:** Mapeado em `docs/2026-10-01_gargalo_amarelo_e_plano_visor.md`, existem 1.850 registros na base com leitura normal sem foto atrelada — a definição dessa política com o cliente representa um ganho direto de 13,5 pontos percentuais no semáforo sem necessidade de inferência de visão.

---

### 1.6 Classificador de Cena ("Tem medidor na foto?")

Implementado em `src/leiturista/scene.py` (MobileNetV3-Small em 320×240):
* **Dados:** 3.247 fotos com rótulos fracos gerados por LLM (`llm_meter_visible`: 2.978 com medidor e 269 sem medidor; split 80/10/10 estratificado com 26 negativos na validação e 28 no teste).
* **Desempenho na Validação:** AUROC de **0,982**, precisão de **86,4%**, sensibilidade (recall) de **73,1%** e F1 de **0,792** na classe minoritária "sem medidor".
* **Desempenho no Teste:** Precisão de **55,0%**, sensibilidade (recall) de **39,3%** e F1 de **0,458** na classe "sem medidor" (queda expressiva em relação à validação devido ao número reduzido de negativos e ao ruído dos rótulos fracos de LLM).
* **Função Operacional:** Encaminha fotos de fachadas, calçadas ou portões (~8% da base) diretamente para **Vermelho** antes de despender tempo computacional executando OCR e detecção pesada.

---

## PARTE 2: Análise de Aderência e Continuidade com a Proposta de ML2 (`Grupo_2_Proposta_Projeto_ML2.pdf`)

A proposta de pesquisa da disciplina **Machine Learning 2** do Grupo 2 (Vision), composta por Angelita, Carolline, Fernando, Guaraci, Ivo, Mikael e João, propõe avançar além da leitura isolada para uma **abordagem integrada de validação de evidências e apoio à decisão operacional**.

Os achados práticos e quantitativos do projeto **Leiturista (P4)** não apenas podem ser aproveitados, como fornecem a **fundamentação empírica exata** exigida pelos 3 pilares da ementa de ML2:

```
                  ┌─────────────────────────────────────────────────────────┐
                  │    Proposta ML2 (Grupo 2 - Vision)                       │
                  │    "Validação de Evidências Fotográficas de Leituristas"│
                  └───────────────────────────┬─────────────────────────────┘
                                              │
         ┌────────────────────────────────────┼────────────────────────────────────┐
         │                                    │                                    │
         ▼                                    ▼                                    ▼
┌──────────────────┐               ┌──────────────────┐               ┌──────────────────┐
│   Eixo 1 (ML2)   │               │   Eixo 2 (ML2)   │               │   Eixo 3 (ML2)   │
│ Transfer Learning│               │ Semi-Supervision.│               │ Human-in-the-Loop│
│   e Adaptação    │               │  e Pseudo-rótulo │               │   & Incerteza    │
└────────┬─────────┘               └────────┬─────────┘               └────────┬─────────┘
         │                                  │                                  │
         ▼                                  ▼                                  ▼
┌──────────────────┐               ┌──────────────────┐               ┌──────────────────┐
│  Achados P4:     │               │  Achados P4:     │               │  Achados P4:     │
│ • PP-OCR / CRNN  │               │ • 5.773 fotos    │               │ • Semáforo V/A/V │
│   superam TrOCR  │               │   "sem_crop" no  │               │ • Calibração de  │
│ • Domain Gap     │               │   campo prontas  │   confiança      │
│   Lab vs Campo   │               │   p/ FixMatch    │ • I100 = Sucesso │
└──────────────────┘               └──────────────────┘               └──────────────────┘
```

---

### Eixo 1: Aprendizado por Transferência (Transfer Learning)

* **O que a proposta de ML2 prevê:**  
  Uso de redes pré-treinadas para localização de medidor/mostrador (YOLO, ResNet, EfficientNet) e reconhecimento de caracteres (OCR), adaptando-as por fine-tuning às condições reais de iluminação, enquadramento e perspectiva.
* **O que o projeto P4 comprovou na prática:**  
  1. *Transferência direta falha (Domain Gap):* O TrOCR-small-printed e o CRNN treinado em bancada (UFPR-AMR) colapsam em fotos reais de campo se não houver adaptação prévia.
  2. *Arquiteturas compactas superam transformers massivos em dados escassos:* O CRNN fine-tunado com data augmentation atingiu **52,1%** de acerto exato em campo, enquanto o TrOCR fine-tunado caiu para **16,8%** devido a overfitting em leitura parcial.
  3. *A detecção de visor é adaptável via fine-tuning:* O PP-OCRv5 fine-tunado aumentou em **+36%** os recortes válidos extraídos.
* **Continuidade imediata para ML2:**  
  A equipe pode utilizar o `DET2` (`pp_ocr_v5_mobile_det_visor_onnx`) e o `crnn_dist_v2_ft.pt` como os **baselines consolidados**, explorando em ML2 novos backbones (ex.: YOLOv8/v11 para visor ou MobileNetV4) e técnicas de fine-tuning com congelamento parcial de camadas.
  > *Atenção à Licença:* A proposta de ML2 cita modelos da família YOLO. Em `docs/2026-10-01_gargalo_amarelo_e_plano_visor.md`, foi registrado que modelos Ultralytics/YOLO possuem licença **AGPL-3.0** (que exige abertura de código derivado para clientes comerciais). Por isso, no projeto P4 priorizou-se arquiteturas permissivas (**Apache 2.0** no PaddleOCR, **BSD** no Torchvision SSDLite e **MIT** no CRNN/TrOCR). Essa consideração enriquece a discussão metodológica do artigo e do projeto de ML2.

---

### Eixo 2: Aprendizado Semi-Supervisionado (A Grande Oportunidade)

* **O que a proposta de ML2 prevê:**  
  Como a anotação manual de 50 mil a 70 mil fotos/mês é inviável, a proposta defende o uso de métodos semi-supervisionados (FixMatch, FlexMatch, FreeMatch, pseudo-rotulagem e regularização por consistência) para aproveitar o grande volume de dados históricos não rotulados.
* **O que o projeto P4 descobriu (O Gargalo dos Dados):**  
  Das 7.265 fotos operacionais da Neoenergia, **5.773 fotos (79,6%) ficaram sem crop de visor**, pois a anotação de bounding box exato inexiste na base histórica (a distribuidora fornece apenas a foto crua e o número faturado).
* **Continuidade imediata para ML2:**  
  Este é o encaixe perfeito para a ementa de ML2:
  * Aplicar **pseudo-rotulagem com limiar adaptativo (FreeMatch/FlexMatch)** sobre as 5.773 fotos de campo sem anotação de visor, utilizando a concordância entre o detector de texto e o detector especializado de visor.
  * Utilizar regularização por consistência (perturbações de iluminação, inversão de polaridade e rotação) para estabilizar o classificador de qualidade/legibilidade.

---

### Eixo 3: Human-in-the-Loop, Calibração de Incerteza e Métricas de Negócio

* **O que a proposta de ML2 prevê:**  
  A solução não visa substituir o humano, mas realizar uma **triagem inteligente** classificando evidências em "aceita", "rejeitada" e "dúvida", equilibrando eficiência operacional e segurança, avaliando o volume de encaminhamento para revisão manual e o tempo de processamento.
* **O que o projeto P4 construiu e validou:**  
  1. *Arquitetura Semáforo:* Já implementada no `service.py` e `ocorrencias.py` com as categorias **Verde** (aceita), **Amarelo** (dúvida / revisão humana) e **Vermelho** (rejeitada / inconsistente).
  2. *Auditoria de Falsos Vermelhos:* O benchmark de 2026-10-08 provou que aumentar a exigência do modelo sem calibração adequada reduz o Amarelo (88,7% $\to$ 76,6%) apenas inflando o Vermelho falso (5,8% $\to$ 16,5%), demonstrando a necessidade científica da calibração de incerteza proposta em ML2.
  3. *Inovação de Regra de Negócio:* Fotos de impedimento de leitura (`I100`, `B100`, etc.) sem medidor são provas positivas da ocorrência (Verde), alinhando a visão computacional ao processo operacional do analista.
  4. *Dashboard de Eficiência:* O `app/monitor.py` já mede latência por estágio e visualiza o semáforo em tempo real.

---

### Conclusão e Recomendação

Os resultados e o código de **P4** formam o **ponto de partida ideal (baseline experimental e infraestrutura pronta)** para a execução do projeto de **ML2**:

1. **Economia de Tempo:** A equipe não precisa recriar pipelines de dados, parse de CSVs da distribuidora, rotinas de pré-processamento ou benchmarks no UFPR-AMR — tudo já está testado e documentado.
2. **Problema Científico Delimitado:** O problema agora é claro: superar o gargalo de 79,6% de fotos não aproveitadas por meio de **aprendizado semi-supervisionado** e refinar a **calibração de incerteza do Semáforo**.
3. **Alinhamento Total:** O projeto de P4 é a prova empírica de conceito que valida as hipóteses levantadas na introdução e justificativa do PDF de ML2.

---

## PARTE 3: Outras Alterações Necessárias no Manuscrito REIC

Além das correções de dados e métricas já aplicadas nas Partes 1 e 2, o manuscrito em formato REIC requer os seguintes ajustes de rigor matemático, redação e template antes da submissão:

1. **Equação (2) — Alinhamento com o código (`src/leiturista/eval.py`):**  
   A fórmula de *Digit Accuracy (DA)* no artigo está escrita como micro-média ($\sum \sum / \sum L_i$), enquanto a implementação real calcula a **macro-média por imagem**:
   $$\text{DA} = \frac{100}{N} \sum_{i=1}^{N} \left( \frac{1}{L_i} \sum_{j=1}^{L_i} \mathbf{1}(\hat{y}_{ij} = y_{ij}) \right)$$
2. **Cabeçalho das páginas 2 a 7:**  
   Substituir o resíduo de template `Viterbo et al. 202X` por **`Santana et al. 202X`** (ou `2026`).
3. **Dados dos autores (pág. 1):**  
   * Preencher o e-mail institucional ausente de `Gabriel Arnaud De Melo Fragoso` (`[Cesar School | ]`).
   * Padronizar o espaçamento após a barra vertical em todos os autores (`[Cesar School | email ]`).
4. **Referências bibliográficas faltantes:**  
   Incluir citações e referências técnicas para os modelos da família **PaddleOCR** (`PP-OCRv5` e `PP-OCRv6 Tiny`).
5. **Padronização de idioma nas citações e revisão tipográfica:**  
   * Trocar `"and"` por `"e"` nas citações em português (`[Kapoor e Narayanan, 2023]`, `[Saito e Rehmsmeier, 2015]`, `[Geifman e El-Yaniv, 2017]`).
   * Corrigir o erro de espaço em `manuscrito.Todos os autores` → `manuscrito. Todos os autores` (pág. 6).
