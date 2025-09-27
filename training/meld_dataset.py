import os
import subprocess
import warnings

import cv2
import numpy as np
import pandas as pd
import torch
import torch.utils.data.dataloader
import torchaudio
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

warnings.filterwarnings("ignore")


class MELDDataset(Dataset):
    def __init__(self, csv_path, video_dir, phase='train'):
        self.data = pd.read_csv(csv_path)
        self.video_dir = video_dir
        self.phase = phase  # 'train', 'val', 'test'
        
        print(f"📊 Dataset {phase} chargé: {len(self.data)} échantillons")
        
        # Tokenizer avec gestion améliorée
        self.tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        
        # Maps pour les labels
        self.emotion_map = {
            'anger': 0, 'disgust': 1, 'fear': 2, 'joy': 3,
            'neutral': 4, 'sadness': 5, 'surprise': 6
        }
        
        self.sentiment_map = {
            'negative': 0, 'neutral': 1, 'positive': 2
        }
        
        # Statistiques des données
        self._analyze_dataset()
    
    def _analyze_dataset(self):
        """Analyse et affiche les statistiques du dataset"""
        print(f"\n📈 ANALYSE DU DATASET {self.phase.upper()}:")
        print(f"📝 Total échantillons: {len(self.data)}")
        print(f"🎭 Distribution des émotions:")
        emotion_counts = self.data['Emotion'].value_counts()
        for emotion, count in emotion_counts.items():
            print(f"   {emotion}: {count} ({count/len(self.data)*100:.1f}%)")
        
        print(f"💭 Distribution des sentiments:")
        sentiment_counts = self.data['Sentiment'].value_counts()
        for sentiment, count in sentiment_counts.items():
            print(f"   {sentiment}: {count} ({count/len(self.data)*100:.1f}%)")
    
    def __len__(self):
        return len(self.data)
    
    def _load_video_frames(self, video_path):
        """Chargement amélioré des frames vidéo avec data augmentation pour l'entraînement"""
        cap = cv2.VideoCapture(video_path)
        frames = []
        
        try:
            if not cap.isOpened():
                raise ValueError(f"❌ Impossible d'ouvrir {video_path}")
            
            # Obtenir le nombre total de frames
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total_frames == 0:
                raise ValueError(f"❌ Vidéo vide: {video_path}")
            
            # Stratégie d'échantillonnage intelligente
            target_frames = 30
            if total_frames >= target_frames:
                # Échantillonnage uniforme si suffisamment de frames
                indices = np.linspace(0, total_frames-1, target_frames, dtype=int)
            else:
                # Répétition si pas assez de frames
                indices = list(range(total_frames)) * (target_frames // total_frames + 1)
                indices = indices[:target_frames]
            
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    continue
                
                # Preprocessing amélioré
                frame = cv2.resize(frame, (224, 224))
                
                # Data augmentation seulement pour l'entraînement
                if self.phase == 'train':
                    # Flip horizontal aléatoire
                    if np.random.random() > 0.5:
                        frame = cv2.flip(frame, 1)
                    
                    # Légère variation de luminosité et contraste
                    alpha = np.random.uniform(0.9, 1.1)  # Contraste
                    beta = np.random.uniform(-10, 10)    # Luminosité
                    frame = cv2.convertScaleAbs(frame, alpha=alpha, beta=beta)
                
                # Normalisation avec mean/std d'ImageNet
                frame = frame.astype(np.float32) / 255.0
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                frame = (frame - mean) / std
                
                frames.append(frame)
                
        except Exception as e:
            raise ValueError(f"❌ Erreur vidéo {video_path}: {str(e)}")
        finally: 
            cap.release()
        
        if len(frames) == 0:
            raise ValueError(f"❌ Aucune frame extraite de {video_path}")
        
        # Padding si nécessaire
        if len(frames) < target_frames:
            frames += [np.zeros_like(frames[0])] * (target_frames - len(frames))
        
        return torch.FloatTensor(np.array(frames)).permute(0, 3, 1, 2)
    
    def _extract_audio_features(self, video_path):
        """Extraction audio améliorée avec gestion du bruit"""
        audio_path = video_path.replace(".mp4", ".wav")
        
        try:
            # Extraction audio avec FFmpeg
            subprocess.run([
                'ffmpeg', '-i', video_path, '-vn', '-acodec', 'pcm_s16le',
                '-ar', '16000', '-ac', '1', audio_path
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            
            # Chargement et preprocessing
            waveform, sample_rate = torchaudio.load(audio_path)
            
            # Resampling si nécessaire
            if sample_rate != 16000:
                resampler = torchaudio.transforms.Resample(sample_rate, 16000)
                waveform = resampler(waveform)
            
            # Spectrogramme Mel avec paramètres optimisés
            mel_spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=16000,
                n_fft=1024,
                hop_length=512,  # Plus de frames temporelles
                n_mels=64,
            )
            
            mel_spec = mel_spectrogram(waveform)
            
            # Log compression pour meilleure dynamique
            mel_spec = torch.log(mel_spec + 1e-6)
            
            # Normalisation robuste
            mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-6)
            
            # Padding/truncation à taille fixe
            target_length = 300  # Augmenté pour plus de contexte
            if mel_spec.shape[2] < target_length:
                padding = target_length - mel_spec.shape[2]
                mel_spec = torch.nn.functional.pad(mel_spec, (0, padding))
            else:
                mel_spec = mel_spec[:, :, :target_length]
            
            return mel_spec
            
        except Exception as e:
            raise ValueError(f"❌ Erreur audio {video_path}: {str(e)}")
        finally:
            if os.path.exists(audio_path):
                os.remove(audio_path)
    
    def __len__(self):
        return len(self.data)
      
    def __getitem__(self, index):
        try:
            if isinstance(index, torch.Tensor):
                index = index.item()
            
            row = self.data.iloc[index]
            
            # Gestion robuste des IDs
            dialogue_id = int(row['Dialogue_ID']) if isinstance(row['Dialogue_ID'], float) else row['Dialogue_ID']
            utterance_id = int(row['Utterance_ID']) if isinstance(row['Utterance_ID'], float) else row['Utterance_ID']
            
            video_filename = f"dia{dialogue_id}_utt{utterance_id}.mp4"
            video_path = os.path.join(self.video_dir, video_filename)
            
            if not os.path.exists(video_path):
                raise FileNotFoundError(f"❌ Fichier vidéo manquant: {video_path}")
            
            # Tokenisation texte avec gestion des cas vides
            utterance_text = str(row['Utterance']).strip()
            if len(utterance_text) == 0:
                utterance_text = "[EMPTY]"
            
            text_inputs = self.tokenizer(
                utterance_text, 
                padding='max_length', 
                truncation=True, 
                max_length=128, 
                return_tensors="pt"
            )
            
            # Extraction des features multimodales
            video_frames = self._load_video_frames(video_path)
            audio_features = self._extract_audio_features(video_path)
            
            # Labels
            emotion_label = self.emotion_map[row['Emotion'].lower()]
            sentiment_label = self.sentiment_map[row['Sentiment'].lower()]
            
            return {
                'text_inputs': {
                    'input_ids': text_inputs['input_ids'].squeeze(),
                    'attention_mask': text_inputs['attention_mask'].squeeze()
                },
                'video_frames': video_frames,
                'audio_features': audio_features,
                'emotion_label': torch.tensor(emotion_label, dtype=torch.long),
                'sentiment_label': torch.tensor(sentiment_label, dtype=torch.long),
                'dialogue_id': dialogue_id,
                'utterance_id': utterance_id
            }
            
        except Exception as e:
            print(f"⚠️  Erreur sur l'échantillon {index}: {str(e)}")
            # Retourner un échantillon vide pour éviter de casser le batch
            return None

def improved_collate_fn(batch):
    """Fonction de collation améliorée avec gestion des échantillons invalides"""
    valid_batch = [item for item in batch if item is not None]
    
    if len(valid_batch) == 0:
        return None
    
    # Séparer les échantillons valides des factices
    real_samples = [item for item in valid_batch if item['dialogue_id'] != -1]
    dummy_samples = [item for item in valid_batch if item['dialogue_id'] == -1]
    
    if len(real_samples) == 0:
        print("⚠️  Batch contenant uniquement des échantillons factices!")
        return None
    
    # Collate seulement les échantillons réels
    try:
        collated_batch = torch.utils.data.dataloader.default_collate(real_samples)
        
        # Ajouter un indicateur de qualité du batch
        collated_batch['batch_quality'] = len(real_samples) / len(valid_batch)
        
        if len(dummy_samples) > 0:
            print(f"⚠️  Batch avec {len(dummy_samples)} échantillons factices sur {len(valid_batch)}")
            
        return collated_batch
        
    except Exception as e:
        print(f"❌ Erreur lors du collate: {str(e)}")
        return None


def prepare_dataloaders(train_csv, train_video_dir, dev_csv, dev_video_dir, 
                       test_csv, test_video_dir, batch_size=32):
    """Préparation des dataloaders avec validation améliorée"""
    
    print("🚀 PRÉPARATION DES DATALOADERS")
    print("=" * 50)
    
    # Création des datasets avec phase spécifiée
    train_dataset = MELDDataset(train_csv, train_video_dir, 'train')
    dev_dataset = MELDDataset(dev_csv, dev_video_dir, 'val')
    test_dataset = MELDDataset(test_csv, test_video_dir, 'test')
    
    # Validation approfondie
    def validate_dataset(dataset, name):
        print(f"\n🔍 VALIDATION {name.upper()}:")
        valid_count = 0
        for i in range(min(20, len(dataset))):  # Test de 20 échantillons
            try:
                sample = dataset[i]
                if sample is not None and sample['dialogue_id'] != -1:
                    valid_count += 1
            except Exception as e:
                print(f"   ❌ Échantillon {i}: {str(e)}")
        
        validity_ratio = valid_count / min(20, len(dataset))
        print(f"   ✅ Échantillons valides: {valid_count}/20 ({validity_ratio*100:.1f}%)")
        return validity_ratio
    
    train_validity = validate_dataset(train_dataset, "train")
    dev_validity = validate_dataset(dev_dataset, "validation")
    test_validity = validate_dataset(test_dataset, "test")
    
    if train_validity < 0.7 or dev_validity < 0.7:
        print("❌ CRITICAL: Datasets trop corrompus pour l'entraînement!")
        return None, None, None
    
    # Création des dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=improved_collate_fn,
    )
    
    dev_loader = DataLoader(
        dev_dataset, batch_size=batch_size,
        collate_fn=improved_collate_fn,
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size,
        collate_fn=improved_collate_fn,
    )
    
    print(f"\n✅ DATALOADERS PRÊTS:")
    print(f"   🏋️  Train: {len(train_loader)} batches")
    print(f"   📊 Validation: {len(dev_loader)} batches") 
    print(f"   🧪 Test: {len(test_loader)} batches")
    
    return train_loader, dev_loader, test_loader


if __name__ == "__main__":
    # Test du dataset
    loader_train, loader_dev, loader_test = prepare_dataloaders(
        '../dataset/train/train_sent_emo.csv', '../dataset/train/train_splits',
        '../dataset/dev/dev_sent_emo.csv', '../dataset/dev/dev_splits_complete',
        '../dataset/test/test_sent_emo.csv', '../dataset/test/output_repeated_splits_test',
    )
    
    if loader_train:
        for batch in loader_train:
            print(f"\n📦 BATCH EXEMPLE:")
            print(f"   Text: {batch['text_inputs']['input_ids'].shape}")
            print(f"   Video: {batch['video_frames'].shape}")
            print(f"   Audio: {batch['audio_features'].shape}")
            print(f"   Emotion labels: {batch['emotion_label'].shape}")
            print(f"   Sentiment labels: {batch['sentiment_label'].shape}")
            print(f"   Batch quality: {batch['batch_quality']:.2f}")
            break
