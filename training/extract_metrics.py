import argparse
import json
import os
import tarfile
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def extract_metrics_from_tar(tar_path):
    """Extrait les métriques d'un fichier model.tar.gz"""
    metrics_data = {}
    
    with tempfile.TemporaryDirectory() as temp_dir:
        with tarfile.open(tar_path, 'r:gz') as tar:
            # Lister tous les fichiers
            members = tar.getnames()
            print(f"Fichiers dans l'archive: {members}")
            
            # Extraire les fichiers de métriques
            for member in members:
                if member.endswith('.json') or member.endswith('.csv'):
                    tar.extract(member, temp_dir)
                    extracted_path = os.path.join(temp_dir, member)
                    
                    if member.endswith('.json'):
                        with open(extracted_path, 'r') as f:
                            metrics_data[member] = json.load(f)
                    elif member.endswith('.csv'):
                        metrics_data[member] = pd.read_csv(extracted_path)
    
    return metrics_data

def extract_metrics_from_dir(dir_path):
    """Extrait les métriques d'un répertoire"""
    metrics_data = {}
    
    for file_path in Path(dir_path).glob('*.json'):
        with open(file_path, 'r') as f:
            metrics_data[file_path.name] = json.load(f)
    
    for file_path in Path(dir_path).glob('*.csv'):
        metrics_data[file_path.name] = pd.read_csv(file_path)
    
    return metrics_data

def analyze_metrics(metrics_data):
    """Analyse les métriques et génère des graphiques"""
    
    print("=== ANALYSE DES MÉTRIQUES D'ENTRAÎNEMENT ===\n")
    
    # Résumé général
    if 'metrics.json' in metrics_data:
        summary = metrics_data['metrics.json']
        print("📊 RÉSUMÉ GÉNÉRAL:")
        print(f"  Meilleure époque: {summary.get('best_epoch', 'N/A')}")
        print(f"  Meilleure perte validation: {summary.get('best_val_loss', 'N/A'):.4f}")
        
        final_metrics = summary.get('final_metrics', {})
        if final_metrics:
            print(f"  Précision émotions: {final_metrics.get('emotion_accuracy', 0):.3f}")
            print(f"  Précision sentiments: {final_metrics.get('sentiment_accuracy', 0):.3f}")
        
        test_results = summary.get('test_results', {})
        if test_results.get('test_completed'):
            print(f"  Test émotions: {test_results['test_metrics'].get('emotion_accuracy', 0):.3f}")
            print(f"  Test sentiments: {test_results['test_metrics'].get('sentiment_accuracy', 0):.3f}")
    
    # Métriques détaillées
    if 'training_metrics.json' in metrics_data:
        full_metrics = metrics_data['training_metrics.json']
        training_info = full_metrics.get('training_info', {})
        
        print(f"\n🔧 CONFIGURATION D'ENTRAÎNEMENT:")
        print(f"  Batch size: {training_info.get('batch_size', 'N/A')}")
        print(f"  Époques: {training_info.get('epochs', 'N/A')}")
        print(f"  Device: {training_info.get('device', 'N/A')}")
        print(f"  Job SageMaker: {training_info.get('sagemaker_job', 'local')}")
        
        data_info = full_metrics.get('data_info', {})
        if data_info:
            print(f"\n📈 DONNÉES:")
            print(f"  Échantillons train: {data_info.get('train_samples', 0):,}")
            print(f"  Échantillons validation: {data_info.get('val_samples', 0):,}")
            print(f"  Échantillons test: {data_info.get('test_samples', 0):,}")
    
    # Analyse de l'historique d'entraînement
    if 'training_history.csv' in metrics_data:
        df = metrics_data['training_history.csv']
        
        print(f"\n📉 HISTORIQUE D'ENTRAÎNEMENT:")
        print(f"  Époques complétées: {len(df)}")
        print(f"  Perte train finale: {df['train_loss'].iloc[-1]:.4f}")
        print(f"  Perte validation finale: {df['val_loss'].iloc[-1]:.4f}")
        print(f"  Meilleure validation: {df['val_loss'].min():.4f} (époque {df.loc[df['val_loss'].idxmin(), 'epoch']})")
        
        # Génération des graphiques
        generate_plots(df)

def generate_plots(df):
    """Génère des graphiques d'analyse"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Analyse de l\'Entraînement', fontsize=16)
    
    # 1. Pertes
    axes[0, 0].plot(df['epoch'], df['train_loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(df['epoch'], df['val_loss'], label='Validation Loss', color='red')
    axes[0, 0].set_xlabel('Époque')
    axes[0, 0].set_ylabel('Perte')
    axes[0, 0].set_title('Évolution des Pertes')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Précision des émotions
    axes[0, 1].plot(df['epoch'], df['val_emotion_acc'], label='Accuracy', color='green')
    axes[0, 1].plot(df['epoch'], df['val_emotion_prec'], label='Precision', color='orange')
    axes[0, 1].set_xlabel('Époque')
    axes[0, 1].set_ylabel('Score')
    axes[0, 1].set_title('Métriques Émotions (Validation)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. Précision des sentiments
    axes[1, 0].plot(df['epoch'], df['val_sentiment_acc'], label='Accuracy', color='purple')
    axes[1, 0].plot(df['epoch'], df['val_sentiment_prec'], label='Precision', color='brown')
    axes[1, 0].set_xlabel('Époque')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Métriques Sentiments (Validation)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Comparaison Émotions vs Sentiments
    axes[1, 1].plot(df['epoch'], df['val_emotion_acc'], label='Émotions', color='green')
    axes[1, 1].plot(df['epoch'], df['val_sentiment_acc'], label='Sentiments', color='purple')
    axes[1, 1].set_xlabel('Époque')
    axes[1, 1].set_ylabel('Accuracy')
    axes[1, 1].set_title('Comparaison Accuracy')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_analysis.png', dpi=300, bbox_inches='tight')
    print(f"  📊 Graphiques sauvegardés: training_analysis.png")
    
    # Statistiques supplémentaires
    print(f"  📈 Amélioration perte validation: {(df['val_loss'].iloc[0] - df['val_loss'].min()):.4f}")
    print(f"  🎯 Meilleure accuracy émotions: {df['val_emotion_acc'].max():.3f}")
    print(f"  🎯 Meilleure accuracy sentiments: {df['val_sentiment_acc'].max():.3f}")

def main():
    parser = argparse.ArgumentParser(description='Extraire et analyser les métriques d\'entraînement')
    parser.add_argument('input', help='Chemin vers model.tar.gz ou répertoire de sortie')
    parser.add_argument('--no-plots', action='store_true', help='Ne pas générer de graphiques')
    
    args = parser.parse_args()
    
    if args.input.endswith('.tar.gz'):
        print(f"Extraction des métriques depuis l'archive: {args.input}")
        metrics_data = extract_metrics_from_tar(args.input)
    else:
        print(f"Lecture des métriques depuis le répertoire: {args.input}")
        metrics_data = extract_metrics_from_dir(args.input)
    
    if not metrics_data:
        print("❌ Aucune métrique trouvée!")
        return
    
    print(f"✅ Fichiers de métriques trouvés: {list(metrics_data.keys())}")
    
    analyze_metrics(metrics_data)
    
    if not args.no_plots and 'matplotlib' in globals():
        print("\nGraphiques générés avec succès!")
    else:
        print("\nInstaller matplotlib pour générer des graphiques: pip install matplotlib")

if __name__ == "__main__":
    main()