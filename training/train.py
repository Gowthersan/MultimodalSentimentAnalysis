import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import os
import shutil
import sys
import traceback
from datetime import datetime

import torch
import torchaudio
from install_ffmpeg import install_ffmpeg
from meld_dataset import prepare_dataloaders
from models import ImprovedMultimodalTrainer, MultimodalSentimentModel
from tqdm import tqdm

# Configuration SageMaker
SM_MODEL_DIR = os.environ.get('SM_MODEL_DIR', ".")
SM_CHANNEL_TRAINING = os.environ.get('SM_CHANNEL_TRAINING', "/opt/ml/input/data/training")
SM_CHANNEL_VALIDATION = os.environ.get('SM_CHANNEL_VALIDATION', "/opt/ml/input/data/validation")
SM_CHANNEL_TEST = os.environ.get('SM_CHANNEL_TEST', "/opt/ml/input/data/test")

# Configuration mémoire GPU optimisée
# os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "expandable_segments:True"

# Configuration mémoire GPU
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = "max_split_size_mb:128"

def setup_logging():
    """Configuration du logging amélioré"""
    import logging

    # Créer un logger personnalisé
    logger = logging.getLogger('MultimodalTraining')
    logger.setLevel(logging.INFO)
    
    # Handler pour fichier
    log_file = os.path.join(SM_MODEL_DIR, 'training.log')
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # Handler pour console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # Format des logs
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # Ajouter les handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def parse_args():
    parser = argparse.ArgumentParser(description="🤖 Entraînement multimodal MELD")
    parser.add_argument("--epochs", type=int, default=20, help="Nombre d'époques")
    parser.add_argument("--batch-size", type=int, default=16, help="Taille des batches")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate initial")

    # Répertoires de données
    parser.add_argument("--train-dir", type=str, default=SM_CHANNEL_TRAINING)
    parser.add_argument("--val-dir", type=str, default=SM_CHANNEL_VALIDATION)
    parser.add_argument("--test-dir", type=str, default=SM_CHANNEL_TEST)
    parser.add_argument("--model-dir", type=str, default=SM_MODEL_DIR)

    return parser.parse_args()


def verify_tensorboard_setup():
    """Vérification et configuration de TensorBoard"""
    tensorboard_dir = '/opt/ml/output/tensorboard/'
    
    print(f"🔍 Vérification de TensorBoard...")
    print(f"   📂 Répertoire: {tensorboard_dir}")
    
    # Créer le répertoire s'il n'existe pas
    os.makedirs(tensorboard_dir, exist_ok=True)
    
    # Vérifier les permissions
    if not os.access(tensorboard_dir, os.W_OK):
        print(f"⚠️  Attention: Pas de permission d'écriture sur {tensorboard_dir}")
        return False
    
    print(f"✅ TensorBoard configuré correctement")
    return True


def setup_gpu_memory():
    """Configuration optimisée de la mémoire GPU"""
    if torch.cuda.is_available():
        print(f"🚀 Configuration GPU...")
        
        # Informations GPU
        device_count = torch.cuda.device_count()
        current_device = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(current_device)
        
        print(f"   🖥️  Appareils disponibles: {device_count}")
        print(f"   🎯 Appareil actuel: {current_device} ({device_name})")
        
        # Réinitialiser les stats mémoire
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()
        
        # Mémoire disponible
        memory_total = torch.cuda.get_device_properties(current_device).total_memory / 1024**3
        memory_allocated = torch.cuda.memory_allocated() / 1024**3
        memory_free = memory_total - memory_allocated
        
        print(f"   💾 Mémoire GPU: {memory_free:.1f}GB libre / {memory_total:.1f}GB total")
        
        return True
    else:
        print("⚠️  GPU non disponible, utilisation du CPU")
        return False


def validate_data_paths(args):
    """Validation des chemins de données"""
    print("📁 Validation des chemins de données...")
    
    paths_to_check = [
        (args.train_dir, "Entraînement"),
        (args.val_dir, "Validation"), 
        (args.test_dir, "Test")
    ]
    
    for path, name in paths_to_check:
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ Répertoire {name} introuvable: {path}")
            
        # Vérifier les fichiers CSV
        csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
        if not csv_files:
            raise FileNotFoundError(f"❌ Aucun fichier CSV trouvé dans {path}")
            
        print(f"   ✅ {name}: {path} ({len(csv_files)} fichiers CSV)")
    
    # Créer le répertoire de sortie
    os.makedirs(args.model_dir, exist_ok=True)
    print(f"   💾 Modèles sauvegardés dans: {args.model_dir}")


def log_system_info():
    """Log des informations système"""
    print("\n" + "="*60)
    print("🖥️  INFORMATIONS SYSTÈME")
    print("="*60)
    
    print(f"🐍 Python: {sys.version.split()[0]}")
    print(f"🔥 PyTorch: {torch.__version__}")
    print(f"🎵 TorchAudio: {torchaudio.__version__}")
    
    if torch.cuda.is_available():
        print(f"⚡ CUDA: {torch.version.cuda}")
        print(f"📊 cuDNN: {torch.backends.cudnn.version()}")
    
    print(f"📅 Démarrage: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)


def main():
    """Fonction principale d'entraînement"""
    try:
        # Configuration initiale
        logger = setup_logging()
        args = parse_args()
        
        print("🚀 DÉMARRAGE DE L'ENTRAÎNEMENT MULTIMODAL")
        print("="*60)
        
        # Vérifications système
        log_system_info()
        
        # Installation FFmpeg
        if not install_ffmpeg():
            logger.error("❌ Échec de l'installation FFmpeg")
            sys.exit(1)
        
        print("✅ FFmpeg installé avec succès")
        print(f"🎵 Backends audio disponibles: {torchaudio.list_audio_backends()}")
        
        # Vérifications
        validate_data_paths(args)
        verify_tensorboard_setup()
        gpu_available = setup_gpu_memory()
        
        device = torch.device('cuda' if gpu_available else 'cpu')
        print(f"🎯 Appareil sélectionné: {device}")

        # Préparation des données
        print("\n📊 PRÉPARATION DES DONNÉES")
        print("-" * 40)
        
        train_loader, val_loader, test_loader = prepare_dataloaders(
            train_csv=os.path.join(args.train_dir, 'train_sent_emo.csv'),
            train_video_dir=os.path.join(args.train_dir, 'train_splits'),
            dev_csv=os.path.join(args.val_dir, 'dev_sent_emo.csv'),
            dev_video_dir=os.path.join(args.val_dir, 'dev_splits_complete'),
            test_csv=os.path.join(args.test_dir, 'test_sent_emo.csv'),
            test_video_dir=os.path.join(args.test_dir, 'output_repeated_splits_test'),
            batch_size=args.batch_size
        )
        
        if not all([train_loader, val_loader, test_loader]):
            logger.error("❌ Échec de la préparation des données")
            sys.exit(1)

        # Initialisation du modèle
        print("\n🤖 INITIALISATION DU MODÈLE")
        print("-" * 40)
        
        model = MultimodalSentimentModel(dropout_rate=0.3).to(device)
        trainer = ImprovedMultimodalTrainer(model, train_loader, val_loader, args.model_dir)
        
        # Statistiques du modèle
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        print(f"📊 Paramètres du modèle:")
        print(f"   🔢 Total: {total_params:,}")
        print(f"   🎯 Entraînables: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")
        
        if gpu_available:
            memory_model = torch.cuda.memory_allocated() / 1024**3
            print(f"   💾 Mémoire GPU utilisée: {memory_model:.2f}GB")

        # Boucle d'entraînement principal
        print(f"\n🏋️  ENTRAÎNEMENT - {args.epochs} ÉPOQUES")
        print("=" * 60)
        
        best_combined_score = 0
        training_metrics = []
        
        for epoch in range(args.epochs):
            epoch_start_time = datetime.now()
            
            try:
                # Phase d'entraînement
                train_losses = trainer.train_epoch(epoch)
                
                # Phase de validation
                val_losses, val_metrics = trainer.evaluate(val_loader, "val", epoch)
                
                # Vérification du meilleur modèle
                current_score = val_metrics.get('combined_score', 0)
                is_best = current_score > best_combined_score
                
                if is_best:
                    best_combined_score = current_score
                    trainer.best_val_metrics.update(val_metrics)
                    trainer.save_checkpoint(epoch, val_metrics, is_best=True)
                
                # Métriques pour SageMaker
                epoch_metrics = {
                    "epoch": epoch + 1,
                    "train_loss": train_losses["total"],
                    "val_loss": val_losses["total"],
                    "val_emotion_accuracy": val_metrics["emotion_accuracy"],
                    "val_emotion_f1": val_metrics["emotion_f1"],
                    "val_sentiment_accuracy": val_metrics["sentiment_accuracy"],
                    "val_sentiment_f1": val_metrics["sentiment_f1"],
                    "val_combined_score": current_score,
                    "is_best": is_best
                }
                
                training_metrics.append(epoch_metrics)
                
                # Log pour SageMaker
                print(json.dumps({
                    "metrics": [
                        {"Name": "train:loss", "Value": train_losses["total"]},
                        {"Name": "validation:loss", "Value": val_losses["total"]},
                        {"Name": "validation:emotion_accuracy", "Value": val_metrics["emotion_accuracy"]},
                        {"Name": "validation:emotion_f1", "Value": val_metrics["emotion_f1"]},
                        {"Name": "validation:sentiment_accuracy", "Value": val_metrics["sentiment_accuracy"]},
                        {"Name": "validation:sentiment_f1", "Value": val_metrics["sentiment_f1"]},
                        {"Name": "validation:combined_score", "Value": current_score},
                    ]
                }))
                
                # Statistiques temporelles et mémoire
                epoch_duration = (datetime.now() - epoch_start_time).total_seconds()
                
                if gpu_available:
                    memory_peak = torch.cuda.max_memory_allocated() / 1024**3
                    memory_current = torch.cuda.memory_allocated() / 1024**3
                    print(f"⏱️  Époque {epoch+1}/{args.epochs} terminée en {epoch_duration:.1f}s")
                    print(f"💾 Mémoire GPU: {memory_current:.2f}GB courante, {memory_peak:.2f}GB pic")
                else:
                    print(f"⏱️  Époque {epoch+1}/{args.epochs} terminée en {epoch_duration:.1f}s")
                
                # Indicateur de progression
                progress_bar = "█" * int((epoch + 1) / args.epochs * 30)
                progress_spaces = "░" * (30 - len(progress_bar))
                progress_percent = (epoch + 1) / args.epochs * 100
                print(f"📊 Progression: [{progress_bar}{progress_spaces}] {progress_percent:.1f}%")
                
                if is_best:
                    print(f"🏆 NOUVEAU RECORD! Score combiné: {current_score:.3f}")
                
                print("-" * 60)
                
                # Nettoyage mémoire périodique
                if (epoch + 1) % 5 == 0 and gpu_available:
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                logger.error(f"❌ Erreur époque {epoch+1}: {str(e)}")
                logger.error(traceback.format_exc())
                continue

        # Évaluation finale sur le test set
        print("\n🧪 ÉVALUATION FINALE SUR LE TEST SET")
        print("=" * 50)
        
        # Charger le meilleur modèle
        best_model_path = os.path.join(args.model_dir, 'model.pth')
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=device))
            print("✅ Meilleur modèle chargé pour l'évaluation finale")
        
        test_losses, test_metrics = trainer.evaluate(test_loader, "test", args.epochs)
        
        # Métriques finales pour SageMaker
        print(json.dumps({
            "metrics": [
                {"Name": "test:loss", "Value": test_losses["total"]},
                {"Name": "test:emotion_accuracy", "Value": test_metrics["emotion_accuracy"]},
                {"Name": "test:emotion_f1", "Value": test_metrics["emotion_f1"]},
                {"Name": "test:sentiment_accuracy", "Value": test_metrics["sentiment_accuracy"]},
                {"Name": "test:sentiment_f1", "Value": test_metrics["sentiment_f1"]},
                {"Name": "test:combined_score", "Value": test_metrics["combined_score"]},
            ]
        }))
        
        # Sauvegarde des métriques complètes
        final_metrics = trainer.save_final_metrics()
        final_metrics.update({
            'training_metrics': training_metrics,
            'test_metrics': test_metrics,
            'best_epoch_metrics': trainer.best_val_metrics,
            'total_epochs': args.epochs,
            'device_used': str(device),
            'batch_size': args.batch_size,
        })
        
        # Sauvegarde JSON finale
        final_metrics_path = os.path.join(args.model_dir, 'final_training_report.json')
        with open(final_metrics_path, 'w') as f:
            json.dump(final_metrics, f, indent=2, default=str)
        
        # Copie des logs TensorBoard vers le répertoire du modèle pour archivage
        try:
            tensorboard_archive = os.path.join(args.model_dir, 'tensorboard_logs')
            if os.path.exists(trainer.log_dir):
                shutil.copytree(trainer.log_dir, tensorboard_archive)
                print(f"📋 Logs TensorBoard archivés dans: {tensorboard_archive}")
        except Exception as e:
            logger.warning(f"⚠️  Impossible d'archiver les logs TensorBoard: {e}")
        
        # Résumé final
        print("\n🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
        print("=" * 60)
        print(f"🏆 Meilleur score combiné: {best_combined_score:.3f}")
        print(f"🎭 Meilleure précision émotions: {trainer.best_val_metrics.get('emotion_f1', 0):.3f}")
        print(f"💭 Meilleure précision sentiments: {trainer.best_val_metrics.get('sentiment_f1', 0):.3f}")
        print(f"🧪 Score test final: {test_metrics.get('combined_score', 0):.3f}")
        print(f"📁 Modèle sauvegardé: {args.model_dir}")
        print(f"📊 Logs TensorBoard: {trainer.log_dir}")
        print(f"📋 Rapport complet: {final_metrics_path}")
        
        # Vérification finale des sauvegardes
        essential_files = [
            'model.pth',
            'metrics.json', 
            'final_training_report.json'
        ]
        
        print(f"\n🔍 VÉRIFICATION DES SAUVEGARDES:")
        all_saved = True
        for filename in essential_files:
            filepath = os.path.join(args.model_dir, filename)
            if os.path.exists(filepath):
                size_mb = os.path.getsize(filepath) / 1024**2
                print(f"   ✅ {filename} ({size_mb:.1f}MB)")
            else:
                print(f"   ❌ {filename} MANQUANT!")
                all_saved = False
        
        if all_saved:
            print("✅ Tous les fichiers essentiels sont sauvegardés!")
        else:
            logger.error("❌ Certains fichiers de sauvegarde sont manquants!")
            return 1
            
        return 0
        
    except Exception as e:
        logger.error(f"❌ Erreur critique dans l'entraînement: {str(e)}")
        logger.error(traceback.format_exc())
        return 1
    
    finally:
        # Nettoyage final
        if 'trainer' in locals():
            trainer.writer.close()
        
        if gpu_available:
            torch.cuda.empty_cache()
        
        print(f"🏁 Entraînement terminé à {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)