# 🎭 Multimodal Emotion Recognition System

Un système d'apprentissage profond multimodal pour la reconnaissance d'émotions et de sentiments dans des conversations vidéo, basé sur le dataset MELD (Multimodal EmotionLines Dataset).

## 📋 Table des matières

- [Introduction](#introduction)
- [Architecture du projet](#architecture-du-projet)
- [Dépendances](#dépendances)
- [Dataset MELD](#dataset-meld)
- [Installation et configuration](#installation-et-configuration)
- [Entraînement du modèle](#entraînement-du-modèle)
- [Déploiement et inférence](#déploiement-et-inférence)
- [Structure des fichiers](#structure-des-fichiers)
- [Utilisation avec AWS SageMaker](#utilisation-avec-aws-sagemaker)
- [Résultats et métriques](#résultats-et-métriques)
- [Citation](#citation)

## 🎯 Introduction

Ce projet implémente un modèle multimodal qui combine trois modalités :

- **Texte** : Transcription des dialogues (BERT)
- **Vidéo** : Expressions faciales et langage corporel (ResNet3D)
- **Audio** : Ton de voix et prosodie (Spectrogrammes Mel)

Le modèle prédit simultanément :

- **7 émotions** : Anger, Disgust, Fear, Joy, Neutral, Sadness, Surprise
- **3 sentiments** : Negative, Neutral, Positive

## 🏗️ Architecture du projet

```
video-sentiments-model/
├── training/                 # Code d'entraînement
│   ├── train.py            # Script principal d'entraînement
│   ├── models.py           # Architecture des modèles
│   ├── meld_dataset.py     # Dataset et preprocessing
│   └── requirements.txt    # Dépendances d'entraînement
├── deployment/              # Code de déploiement
│   ├── inference.py        # Script d'inférence
│   └── model/              # Modèles entraînés
├── dataset/                 # Dataset MELD
│   ├── train/              # Données d'entraînement
│   ├── dev/                # Données de validation
│   └── test/               # Données de test
├── train_sagemaker.py      # Configuration SageMaker
└── view_logs_sagemaker.py # Visualisation des logs AWS
```

## 📦 Dépendances

### Core dependencies (requirements.txt)

```python
torch==2.0.1
torchaudio==2.0.2
torchvision==0.15.2
transformers==4.40.2
tqdm==4.66.1
pandas==2.0.3
boto3==1.34.144
numpy==1.24.4
opencv-python==4.8.0.74
scikit-learn==1.3.2
tensorboard==2.15.2
soundfile==0.12.1
```

### Dépendances supplémentaires pour l'inférence

```python
whisper  # Transcription audio
fastapi  # API serveur (optionnel)
```

## 📊 Dataset MELD

Le Multimodal EmotionLines Dataset contient :

- **13,000+ utterances** provenant de la série Friends
- **1,300+ dialogues** multipartites
- **3 modalités** : texte, audio, vidéo
- **Annotations** : 7 émotions + 3 sentiments

### Structure des données

```
dataset/
├── train/
│   ├── train_sent_emo.csv      # Métadonnées d'entraînement
│   └── train_splits/           # Vidéos d'entraînement
├── dev/
│   ├── dev_sent_emo.csv        # Métadonnées de validation
│   └── dev_splits_complete/    # Vidéos de validation
└── test/
    ├── test_sent_emo.csv       # Métadonnées de test
    └── output_repeated_splits_test/  # Vidéos de test
```

## 🚀 Installation et configuration

### 1. Cloner le repository

```bash
git clone <repository-url>
cd video-sentiments-model
```

### 2. Installer les dépendances

```bash
pip install -r training/requirements.txt
```

### 3. Installer FFmpeg (requis)

```bash
# Sur Ubuntu/Debian
sudo apt-get install ffmpeg

# Sur macOS avec Homebrew
brew install ffmpeg

# Sur Windows avec Chocolatey
choco install ffmpeg
```

### 4. Télécharger le dataset MELD

Le dataset doit être placé dans le dossier `dataset/`. Les fichiers vidéo doivent être organisés selon la structure décrite ci-dessus.

## 🏋️ Entraînement du modèle

### Entraînement local

```bash
cd training
python train.py \
    --epochs 20 \
    --batch-size 16 \
    --learning-rate 0.001 \
    --train-dir ../dataset/train \
    --val-dir ../dataset/dev \
    --test-dir ../dataset/test \
    --model-dir ../deployment/model
```

### Entraînement avec AWS SageMaker

```bash
python train_sagemaker.py
```

### Paramètres d'entraînement

- **Époques** : 20-25 (configurable)
- **Taille de batch** : 16-32
- **Learning rate** : 0.001 avec scheduler cosine annealing
- **Optimiseur** : AdamW avec weight decay
- **Loss** : CrossEntropy avec label smoothing et class weights

## 🤖 Architecture du modèle

### Encodeurs multimodaux

1. **TextEncoder** : BERT-base avec attention multi-têtes
2. **VideoEncoder** : ResNet3D-18 pré-entraîné
3. **AudioEncoder** : CNN 1D avec spectrogrammes Mel

### Fusion multimodale

- **CrossModalAttention** : Attention croisée entre modalités
- **FusionLayer** : Réseau fully-connected avec normalisation

### Têtes de classification

- **EmotionClassifier** : 7 classes (émotions)
- **SentimentClassifier** : 3 classes (sentiments)

## 🔍 Déploiement et inférence

### Chargement du modèle

```python
from deployment.inference import model_fn, predict_fn

# Charger le modèle
model_dict = model_fn("deployment/model")

# Faire une prédiction
predictions = predict_fn({"video": "chemin/vers/video.mp4"}, model_dict)
```

### Utilisation en ligne de commande

```bash
python deployment/inference.py
```

### Format de sortie

```json
{
  "utterances": [
    {
      "start_time": 10.5,
      "end_time": 12.3,
      "text": "I'm really happy about this!",
      "emotions": [
        { "label": "joy", "confidence": 0.85 },
        { "label": "neutral", "confidence": 0.1 },
        { "label": "surprise", "confidence": 0.05 }
      ],
      "sentiments": [
        { "label": "positive", "confidence": 0.9 },
        { "label": "neutral", "confidence": 0.08 },
        { "label": "negative", "confidence": 0.02 }
      ]
    }
  ]
}
```

## ☁️ Utilisation avec AWS SageMaker

### Configuration

Le projet est configuré pour s'exécuter sur AWS SageMaker avec :

- **Instance** : ml.g5.xlarge (GPU)
- **Stockage** : S3 pour les données et modèles
- **Monitoring** : TensorBoard intégré

### Lancement de l'entraînement

```python
python train_sagemaker.py
```

### Visualisation des logs

```python
python view_logs_sagemaker.py
```

## 📈 Résultats et métriques

Le modèle produit plusieurs métriques :

- **Accuracy** : Précision par classe
- **F1-score** : Score F1 pondéré
- **Combined score** : Moyenne F1 émotions + sentiments

### Métriques de suivi

- Loss d'entraînement et validation
- Utilisation mémoire GPU
- Learning rates par groupe de paramètres
- TensorBoard integration

## 🗂️ Structure des fichiers

### Fichiers principaux

- `training/train.py` - Script principal d'entraînement
- `training/models.py` - Architecture des modèles
- `training/meld_dataset.py` - Preprocessing des données
- `deployment/inference.py` - Script d'inférence
- `train_sagemaker.py` - Configuration AWS SageMaker

### Fichiers de configuration

- `requirements.txt` - Dépendances Python
- `dataset/README.txt` - Documentation du dataset

## 📊 Performance

Le modèle atteint typiquement :

- **F1-score émotions** : ~0.45-0.55
- **F1-score sentiments** : ~0.65-0.75
- **Score combiné** : ~0.55-0.65

(Note : Les performances varient selon la configuration d'entraînement)

## 🎯 Utilisation avancée

### Fine-tuning

```python
# Modifier les learning rates par modalité
optimizer = torch.optim.AdamW([
    {'params': model.text_encoder.parameters(), 'lr': 8e-6},
    {'params': model.video_encoder.parameters(), 'lr': 8e-5},
    {'params': model.audio_encoder.parameters(), 'lr': 8e-5},
    # ...
])
```

### Data augmentation

Les techniques d'augmentation incluent :

- Flip horizontal aléatoire pour la vidéo
- Variation de luminosité/contraste
- Normalisation ImageNet

### Export du modèle

```python
# Sauvegarder pour la production
torch.save(model.state_dict(), "model.pth")
```

## 🔧 Dépannage

### Problèmes courants

1. **FFmpeg manquant** : Installer FFmpeg système
2. **Mémoire GPU insuffisante** : Réduire batch size
3. **Fichiers vidéo manquants** : Vérifier la structure du dataset

### Optimisation mémoire

```python
# Configuration mémoire GPU
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "max_split_size_mb:128"
```

## 📚 Citation

Si vous utilisez ce code ou le dataset MELD, veuillez citer :

```bibtex
@inproceedings{poria2018meld,
  title={MELD: A Multimodal Multi-Party Dataset for Emotion Recognition in Conversations},
  author={Poria, Soujanya and Hazarika, Devamanyu and Majumder, Navonil and Naik, Gautam and Cambria, Erik and Mihalcea, Rada},
  booktitle={Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics},
  year={2019}
}
```

## 📞 Support

Pour toute question ou problème :

1. Vérifier les issues GitHub existantes
2. Consulter la documentation du dataset MELD
3. Ouvrir une nouvelle issue avec les détails du problème

## 📄 Licence

Ce projet utilise le dataset MELD qui est disponible pour la recherche académique. Veuillez consulter les conditions d'utilisation du dataset.

---

**Note** : Ce projet est conçu pour la recherche et peut nécessiter des ajustements pour une utilisation en production. Les performances peuvent varier selon la qualité des données et la configuration matérielle.
