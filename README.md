# MiSonGyny 2026 — Detección de Misoginia en Letras de Canciones

Solución para la competencia **[IberLEF MiSonGyny 2026](https://codalab.lisn.upsaclay.fr/competitions/22033)**: detección y clasificación automática de discurso misógino en letras de canciones en español usando NLP y modelos de lenguaje preentrenados.

---

## Tabla de Contenidos

- [Descripción del Problema](#descripción-del-problema)
- [Tareas de la Competencia](#tareas-de-la-competencia)
- [Resultados](#resultados)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Datos](#datos)
- [Instalación](#instalación)
- [Uso](#uso)
- [Modelo y Arquitectura](#modelo-y-arquitectura)
- [Decisiones de Diseño](#decisiones-de-diseño)
- [Dependencias](#dependencias)

---

## Descripción del Problema

La misoginia en la música normaliza actitudes de violencia, sexualización y cosificación hacia las mujeres. Detectarla automáticamente en el lenguaje informal y culturalmente cargado de las letras de canciones en español representa un reto significativo para los modelos de NLP actuales.

**Competencia:** IberLEF 2026 — Shared Task on Misogyny Identification in Song Lyrics  
**Idioma:** Español  
**Plataforma:** Codabench  
**Métrica principal:** F1-macro

---

## Tareas de la Competencia

| Task | Tipo | Descripción | Clases |
|------|------|-------------|--------|
| **Task 1** | Clasificación binaria | ¿La letra contiene discurso misógino? | `M` / `NM` |
| **Task 2** | Clasificación multi-etiqueta | ¿Qué tipo de misoginia contiene? (solo canciones M) | `S` (Sexualización), `V` (Violencia), `H` (Odio) |
| **Task 3** | Clasificación binaria | ¿La letra refuerza estereotipos de género? (solo canciones M) | `Y` / `N` |

---

## Resultados

Modelo base: `bertin-project/bertin-roberta-base-spanish` (RoBERTa entrenado en español por el Barcelona Supercomputing Center).

| Task | F1-macro | Épocas |
|------|----------|--------|
| Task 1 — Detección de Misoginia | **0.7989** | 5 |
| Task 2 — Tipo de Misoginia | **0.6416** | 5 |
| Task 3 — Estereotipos de Género | **0.7155** | 5 |

Los notebooks [`01_eda.ipynb`](notebooks/01_eda.ipynb) y [`02_model_demo.ipynb`](notebooks/02_model_demo.ipynb) documentan el análisis exploratorio completo y la verificación de predicciones con matrices de confusión y curvas de entrenamiento.

---

## Estructura del Proyecto

```
misongyny-2026/
├── data/
│   ├── raw/                        # CSVs originales de Codabench (no versionados)
│   │   ├── train_pahse_misongyny_26.csv   # 2 303 canciones con etiquetas
│   │   └── public_test.csv               # 576 canciones (solo lyrics)
│   └── processed/                  # Datos preprocesados (generados automáticamente)
├── models/
│   ├── task1/best/                 # Mejor modelo Task 1 (guardado por Trainer)
│   ├── task2/best/                 # Mejor modelo Task 2
│   └── task3/best/                 # Mejor modelo Task 3
├── notebooks/
│   ├── 01_eda.ipynb                # Análisis exploratorio con visualizaciones
│   └── 02_model_demo.ipynb         # Demo de predicciones y métricas finales
├── src/
│   ├── data_loader.py              # Carga, limpieza y construcción de datasets
│   ├── train.py                    # Entrenamiento de los 3 modelos (CLI)
│   ├── train_advanced.py           # Variante con Focal Loss y EarlyStopping
│   └── predict.py                  # Inferencia y generación del ZIP de submission
├── submissions/
│   ├── task_1_predictions.csv      # Predicciones Task 1 (576 filas)
│   ├── task_2_predictions.csv      # Predicciones Task 2 (576 filas)
│   ├── task_3_predictions.csv      # Predicciones Task 3 (576 filas)
│   └── submission.zip              # ZIP listo para subir a Codabench
├── pyproject.toml                  # Configuración del proyecto (uv)
└── README.md
```

---

## Datos

Los datos provienen de la plataforma Codabench y **no están incluidos en este repositorio** por restricciones de la competencia. Para reproducir el proyecto, descárgalos y colócalos en `data/raw/`.

| Archivo | Filas | Columnas clave |
|---------|-------|----------------|
| `train_pahse_misongyny_26.csv` | 2 303 | `lyrics`, `is_misogynistic`, `type_sexualization`, `type_violence`, `type_hate`, `has_gender_stereotype` |
| `public_test.csv` | 576 | `lyrics` |

**Distribución de clases en train:**

- **Task 1:** 44% M / 56% NM (desbalance leve)
- **Task 2** (solo canciones M, n≈1009): Sexualización 80% pos · Violencia 31% pos · Odio 58% pos
- **Task 3** (solo canciones M con etiqueta): 68% Y / 32% N

---

## Instalación

El proyecto usa [`uv`](https://github.com/astral-sh/uv) como gestor de paquetes.

```bash
# 1. Clonar el repositorio
git clone https://github.com/TU_USUARIO/misongyny-2026.git
cd misongyny-2026

# 2. Crear entorno virtual e instalar dependencias
uv venv
source .venv/bin/activate

uv pip install torch transformers datasets accelerate \
               scikit-learn pandas numpy sentencepiece
```

El modelo `bertin-project/bertin-roberta-base-spanish` se descarga automáticamente desde Hugging Face en el primer entrenamiento (~500 MB, se cachea en `~/.cache/huggingface/`).

---

## Uso

Todos los scripts se ejecutan desde la raíz del proyecto con `uv run python src/<script>.py`.

### 1. Entrenar los modelos

```bash
# Entrenar cada tarea por separado
uv run python src/train.py --task 1 --epochs 5 --batch_size 16
uv run python src/train.py --task 2 --epochs 5 --batch_size 16
uv run python src/train.py --task 3 --epochs 5 --batch_size 16
```

Los modelos se guardan automáticamente en `models/task{N}/best/` (mejor checkpoint según F1-macro en validación).

Parámetros disponibles:

| Argumento | Default | Descripción |
|-----------|---------|-------------|
| `--task` | requerido | Subtarea (1, 2 o 3) |
| `--epochs` | 5 | Número de épocas |
| `--batch_size` | 16 | Tamaño de batch |
| `--lr` | 2e-5 | Learning rate |
| `--model_name` | bertin-project/bertin-roberta-base-spanish | Modelo HuggingFace |
| `--output_dir` | models/task{N} | Directorio de salida |

### 2. Generar predicciones y submission

```bash
uv run python src/predict.py \
    --test_file data/raw/public_test.csv \
    --output_dir submissions/
```

Genera los 3 CSVs con el formato exacto de Codabench y los comprime en `submissions/submission.zip`.

### 3. Verificar resultados (notebooks)

```bash
jupyter lab notebooks/
```

- **`01_eda.ipynb`** — Distribución de clases, análisis de longitud de letras, ejemplos etiquetados.
- **`02_model_demo.ipynb`** — Curvas de entrenamiento, matrices de confusión, reporte de clasificación y demo de predicciones.

---

## Modelo y Arquitectura

**Modelo base:** [`bertin-project/bertin-roberta-base-spanish`](https://huggingface.co/bertin-project/bertin-roberta-base-spanish)

- Arquitectura: RoBERTa-base (~125M parámetros)
- Vocabulario: 50 265 tokens (BPE)
- Preentrenado en: corpus español (CCNet, Wikipedia, mC4) por el Barcelona Supercomputing Center
- Longitud máxima: 512 tokens (≈33% de las canciones superan este límite; se aplica truncación)

**Cabezas de clasificación:**

| Task | Tipo de pérdida | Tratamiento del desbalance |
|------|-----------------|---------------------------|
| Task 1 | `CrossEntropyLoss` | `class_weight` balanceado (sklearn) |
| Task 2 | `BCEWithLogitsLoss` | `pos_weight` por etiqueta (neg/pos ratio) |
| Task 3 | `CrossEntropyLoss` | `class_weight` balanceado (sklearn) |

**Configuración de entrenamiento:**

```python
TrainingArguments(
    num_train_epochs=5,
    per_device_train_batch_size=16,
    learning_rate=2e-5,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="eval_f1_macro",
)
```

Aceleración: Apple Silicon MPS (`torch.backends.mps`) — sin `fp16` (no compatible con MPS).

---

## Decisiones de Diseño

**¿Por qué BERTIN y no PlanTL-GOB-ES/roberta-base-bne?**  
El repositorio de `roberta-base-bne` en Hugging Face solo contiene `.gitattributes` y `README.md` — los pesos del modelo fueron eliminados. BERTIN es un modelo equivalente (misma arquitectura RoBERTa, entrenado en español por el mismo equipo del BSC).

**¿Por qué Tasks 2 y 3 solo usan canciones M?**  
Las canciones NM tienen celdas vacías estructurales en las columnas de tipo y estereotipo, no ausencia aleatoria. Incluirlas con zeros haría que el modelo aprenda a ignorar la clase positiva en lugar de detectarla.

**¿Por qué split 90/10 estratificado?**  
Con 2303 muestras para Task 1 y ~900 para Tasks 2/3, un split 10% da validaciones de ~100-230 muestras — suficiente para medir F1-macro con buena estabilidad sin sacrificar demasiado training data.

---

## Dependencias

| Paquete | Versión |
|---------|---------|
| `torch` | 2.11.0 |
| `transformers` | 5.8.0 |
| `datasets` | 4.8.5 |
| `accelerate` | 1.13.0 |
| `scikit-learn` | 1.8.0 |
| `pandas` | 3.0.2 |
| `numpy` | 2.4.4 |
| `sentencepiece` | 0.2.1 |
| `huggingface-hub` | 1.13.0 |
