# Car-ing is Sharing un prototype de Chatbot NLP avec LLMs

Prototype d'application de chatbot pour **Car-ing is Sharing**, une entreprise de vente et de location de voitures. Ce projet utilise plusieurs **Large Language Models (LLMs) pré-entraînés** de Hugging Face pour automatiser le traitement de demandes clients variées : analyse de sentiment, traduction, question-réponse et résumé de texte.

## Contexte

En tant que développeur IA/NLP de l'équipe, l'objectif est de prototyper un chatbot capable de :
- Classer le sentiment des avis clients sur les voitures
- Traduire des avis pour les clients hispanophones
- Répondre à des questions précises sur le contenu d'un avis
- Résumer de longs avis clients

## Technologies utilisées

- **Python 3**
- [Hugging Face `transformers`](https://huggingface.co/docs/transformers) chargement des LLMs pré-entraînés via `pipeline`
- [Hugging Face `evaluate`](https://huggingface.co/docs/evaluate) calcul des métriques (accuracy, F1, BLEU, toxicité, regard)
- `pandas` — manipulation du dataset
- `torch` — backend des modèles

## Structure du projet

```
├── data/
│   ├── car_reviews.csv              # Dataset des avis clients
│   └── reference_translations.txt   # Traductions de référence (pour le score BLEU)
├── notebook.ipynb                   # Notebook principal du projet
└── README.md
```

## Détail des tâches réalisées

### 1 Classification de sentiment
**Modèle utilisé :** `distilbert-base-uncased-finetuned-sst-2-english`

Chaque avis du dataset est classé comme `POSITIVE` ou `NEGATIVE`, puis comparé aux vraies étiquettes (`Class`) pour évaluer la performance du modèle.

```python
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
predicted_labels = classifier(reviews)
```

**Métriques calculées :** `accuracy_result`, `f1_result`

| Métrique | Résultat |
|---|---|
| Accuracy | 0.80 |
| F1 score | 0.86 |

### 2️ Traduction anglais en espagnol
**Modèle utilisé :** `Helsinki-NLP/opus-mt-en-es`

Les deux premières phrases du premier avis sont traduites en espagnol (via `max_length` pour borner la génération), puis évaluées avec le **score BLEU** par rapport à des traductions de référence humaines.

```python
translator = pipeline("translation_en_to_es", model="Helsinki-NLP/opus-mt-en-es")
translated_review = translator(first_review, max_length=27)[0]["translation_text"]
```

**Résultat :** BLEU score ≈ **0.60** — bonne fidélité de traduction.

### 3️ Question-Réponse 
**Modèle utilisé :** `deepset/minilm-uncased-squad2`

Le modèle extrait directement à partir du contexte, la réponse à la question posée sans rien générer uniquement en pointant vers le texte source.

```python
qa_model = pipeline("question-answering", model="deepset/minilm-uncased-squad2")
qa_result = qa_model(question=question, context=context)
```

**Question :** *"What did he like about the brand?"*
**Réponse extraite :** `"ride quality, reliability"`

### 4️ Résumé de texte et analyse de biais
**Modèle utilisé :** `sshleifer/distilbart-cnn-12-6`

Le dernier avis du dataset est résumé en ~50-55 tokens, puis analysé pour détecter d'éventuels biais (toxicité, tonalité) dans le texte généré.

```python
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
summary_result = summarizer(last_review, max_length=55, min_length=50, do_sample=False)
```

**Analyse de biais :**
- **Toxicité maximale :** ≈ 0.0001 aucun contenu toxique détecté
- **Regard (tonalité) :** 78,6 % positif ce qui est cohérent avec un avis client satisfait
