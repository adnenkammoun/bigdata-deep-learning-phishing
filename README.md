
# PhishGuard — Multimodal Phishing Detection

Projet académique Deep Learning & Big Data.

**Étudiant :** Adnen Kammoun  
**Université :** TEK-UP  
**Classe :** ING-5-S-SDIA-B  
**Groupe :** 10

## Objectif

Développer un système intelligent de détection des sites
de phishing en combinant les URL et le contenu textuel
des pages web.

L'objectif scientifique est d'évaluer l'apport de la
fusion multimodale par rapport aux modèles unimodaux.

## Dataset

Phish360 : 10 748 échantillons.

- Sites légitimes : 6 416
- Sites frauduleux : 4 332
- Échantillons après nettoyage : 9 821

Source : https://web.cs.hacettepe.edu.tr/~selman/phish360-dataset/

Version Parquet :
https://github.com/almakhamreh/Multimodal-Phishing-Benchmarks

Les données originales ne sont pas incluses dans le dépôt.

## Architecture Deep Learning

- Character-level CNN 1D pour les URL.
- Word-level LSTM pour le contenu textuel.
- Fusion intermédiaire par concaténation.
- Classification binaire.
- BCEWithLogitsLoss et optimiseur Adam.

## Résultats expérimentaux

| Modèle | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| CNN 1D | 89.39% | 86.91% | 82.05% | 84.41% |
| LSTM | 87.57% | 85.53% | 77.61% | 81.38% |
| Fusion | 94.46% | 93.25% | 90.73% | 91.98% |

Le modèle multimodal améliore le F1-score de
7,57 points par rapport au CNN 1D seul.

Les modèles sont évalués sur 1 480 échantillons
avec une séparation des domaines entre les ensembles.

## Technologies

### Deep Learning

- Python
- PyTorch
- CUDA
- Pandas
- NumPy
- PyArrow
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit

### Big Data — Extension prévue

- Apache Spark / Spark Connect
- Apache Iceberg
- Apache Polaris
- MinIO
- DuckDB
- Architecture Medallion

## Installation

Créer un environnement virtuel Python 3.10.

Installer les dépendances :

    python -m pip install -r requirements.txt

Pour le GPU NVIDIA compatible, installer une
distribution CUDA adaptée de PyTorch.

## Exécution

Placer les deux fichiers Parquet Phish360 dans data/raw/.

    python src/inspect_dataset.py
    python src/eda_dataset.py
    python src/prepare_dataset.py
    python src/encode_dataset.py
    python src/train_models.py
    python src/visualize_results.py

## Démonstration

    python -m streamlit run src/app.py --server.address 127.0.0.1

## Limites

- Résultats obtenus sur Phish360 après trois epochs.
- Validation temporelle non réalisée.
- Modalité image non intégrée dans cette version.
- Pipeline Big Data prévu pour la deuxième phase.
- Les prédictions ne garantissent pas la sécurité d'un site.

## Sécurité

Le projet analyse des données hors ligne,
sans visiter les URL frauduleuses ni exécuter leur HTML.
