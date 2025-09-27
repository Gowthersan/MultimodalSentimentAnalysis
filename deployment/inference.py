import os
import subprocess
import sys

import cv2
import numpy as np
import torch
import torchaudio
import whisper
from models import MultimodalSentimentModel
from transformers import AutoTokenizer

EMOTION_MAP = {
  0: 'anger', 1: 'disgust', 2: 'fear', 3: 'joy',
  4: 'neutral', 5: 'sadness', 6: 'surprise'}

SENTIMENT_MAP = {
  0: 'negative', 1: 'neutral', 2: 'positive'}


def install_ffmpeg():
    print("Début de l'installation de FFMPEG...")
    
    try:
        # 1. Installer ffmpeg-python (wrapper Python)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ffmpeg-python==0.2.0"])
        print("✅ ffmpeg-python installé avec succès.")
    except subprocess.CalledProcessError as e:
        print(f"❌ Erreur lors de l'installation de ffmpeg-python: {e}")
        return False

    try:
        # 2. Télécharger le binaire ffmpeg
        subprocess.check_call([
            "wget", 
            "https://johnvansickle.com/ffmpeg/releases/ffmpeg-release-amd64-static.tar.xz",
            "-O", 
            "/tmp/ffmpeg.tar.xz"  # ✅ Correction: même nom que dans tar
        ])
        print("✅ FFMPEG téléchargé.")

        # 3. Extraire l'archive
        subprocess.check_call(["tar", "-xf", "/tmp/ffmpeg.tar.xz", "-C", "/tmp/"])
        print("✅ FFMPEG extrait.")

        # 4. Trouver et installer le binaire
        result = subprocess.run([
            "find", "/tmp", "-name", "ffmpeg", "-type", "f"
        ], capture_output=True, text=True)
        
        if not result.stdout.strip():
            print("❌ Binaire ffmpeg non trouvé après extraction.")
            return False
            
        ffmpeg_path = result.stdout.strip().split('\n')[0]  # Prendre le premier résultat
        print(f"✅ FFMPEG trouvé à: {ffmpeg_path}")

        # 5. Copier vers /usr/local/bin
        subprocess.check_call(["cp", ffmpeg_path, "/usr/local/bin/ffmpeg"])
        subprocess.check_call(["chmod", "+x", "/usr/local/bin/ffmpeg"])
        print("✅ FFMPEG binaire installé.")

    except Exception as e:
        print(f"❌ Erreur lors de l'installation du binaire FFMPEG: {e}")
        # Ne pas arrêter l'entraînement - continuer avec ffmpeg-python seulement
        print("⚠️ Continuation avec ffmpeg-python uniquement...")
        return True  # Retourner True pour continuer

    # 6. Vérifier l'installation
    try:
        result = subprocess.run(["ffmpeg", "-version"], 
                              capture_output=True, text=True, check=True)
        print("✅ FFMPEG installé et fonctionnel:")
        print(result.stdout.split('\n')[0])  # Première ligne seulement
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("⚠️ Binaire ffmpeg non disponible, mais ffmpeg-python est installé.")
        return True  # Continuer quand même

if __name__ == "__main__":
    success = install_ffmpeg()
    if not success:
        print("Erreur : Impossible d'installer FFMPEG. L'entrainement ne peut pas continuer.")
        sys.exit(1)
    
    print("🚀 Démarrage de l'entraînement...")
    # Votre code d'entraînement ici

class VideoProcessor:
  def process_video(self, video_path):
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

class AudioPorcessor:
  def extract_features(self, video_path, max_length=300):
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

class VideoUttranceProcessor:
  def __init__(self):
      self.video_processor = VideoProcessor()
      self.audio_processor = AudioPorcessor()

      def extract_segment(self, video_path, start_time, end_time, temp_dir="/tmp"):
        os.makedirs(temp_dir, exist_ok=True)
        segment_path = os.path.join(temp_dir, f"segment_{start_time}_{end_time}.mp4")

        subprocess.run([
            'ffmpeg',
            '-i', video_path,
            '-ss', str(start_time),
            '-to', str(end_time),
            '-c:v', 'libx264',
            '-c:a', 'aac',
            '-y',
            segment_path
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        if not os.path.exists(segment_path) or os.path.getsize(segment_path) == 0:
            raise ValueError(f"❌ Erreur lors de la segmentation de {segment_path}")
        
        return segment_path

def model_fn(model_dir):
    # Load the model for inference
    if not install_ffmpeg():
        raise RuntimeError(
            "❌ Échec de l'installation FFmpeg - Requis pour l'entraînement")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultimodalSentimentModel().to(device)

    model_path = os.path.join(model_dir, 'model.pth')
    if not os.path.exists(model_path):
        model_path = os.path.join(model_dir, "model", 'model.pth')
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                "❌ Le fichier du modèle est introuvable sur : " + model_path)

    print("🚀 Chargement du modèle depuis : " + model_path)
    model.load_state_dict(torch.load(
        model_path, map_location=device, weights_only=True))
    model.eval()

    return {
        'model': model,
        'tokenizer': AutoTokenizer.from_pretrained('bert-base-uncased'),
        'transcriber': whisper.load_model(
            "base",
            device="cpu" if device.type == "cpu" else device,
        ),
        'device': device
    }

def predict_fn(input_data, model_dict):
    model = model_dict['model']
    tokenizer = model_dict['tokenizer']
    device = model_dict['device']

    video_path = input_data['video']
    
    result = model_dict['transcriber'].transcribe(video_path, word_timestamps=True)

    utterance_processor = VideoUttranceProcessor()
    predictions = []

    for segment in result['segments']:
      try:
        segment_path = utterance_processor.extract_segment(
            video_path, segment['start'], segment['end'])
        
        video_frames = utterance_processor.video_processor.process_video(segment_path)
        audio_features = utterance_processor.audio_processor.extract_features(segment_path)
        text_inputs = tokenizer(
            segment['text'], 
            padding='max_length', 
            truncation=True, 
            max_length=128, 
            return_tensors="pt"
        )
        
        # Préparation des données sur le device
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        video_frames = video_frames.unsqueeze(0).to(device)
        audio_features = audio_features.unsqueeze(0).to(device)
        
        # Récupérer les prédictions
        with torch.inference_mode():
          outputs = model(text_inputs, video_frames, audio_features)
          emotion_output = outputs['emotions']
          sentiment_output = outputs['sentiments']

          # Récupérer les probabilités
          emotion_probs = torch.softmax(emotion_output, dim=1)[0]
          sentiment_probs = torch.softmax(sentiment_output, dim=1)[0]
          
          # Récupérer les indices des classes les plus probables
          emotion_values, emotion_indices = torch.topk(emotion_probs, 3)
          sentiment_values, sentiment_indices = torch.topk(sentiment_probs, 3)
          
        predictions.append({
          "start_time": segment['start'],
          "end_time": segment['end'],
          "text": segment['text'],
          "emotions": [
                    {"label": EMOTION_MAP[idx.item()], "confidence": conf.item()} for idx, conf in zip(emotion_indices, emotion_values)
                ],
          "sentiments": [
                    {"label": SENTIMENT_MAP[idx.item()], "confidence": conf.item()} for idx, conf in zip(sentiment_indices, sentiment_values)
                ]
        })

      except Exception as e:
        print(f"❌ Erreur lors de la segmentation de {segment_path}: {str(e)}")
      finally:
        if os.path.exists(segment_path):
            os.remove(segment_path)
            
    return {"utterances": predictions}

def process_local_video(video_path, model_dir="model"):
  model_dict = model_fn(model_dir)

  input_data = { 'video': video_path }

  predictions = predict_fn(input_data, model_dict)
  
  for utterance in predictions['utterances']:
    print("\nUtterance:")
    print(f"🕓 Début: [{utterance['start_time']:.2f} - Fin: {utterance['end_time']:.2f}s]")
    print(f"📝 Texte: {utterance['text']}")
    print("🎭 Emotions: ")
    for emotion in utterance['emotions']:
      print(f"   {emotion['label']} ({emotion['confidence']:.2f})")
    print("💭 Sentiments: ")
    for sentiment in utterance['sentiments']:
      print(f"   {sentiment['label']} ({sentiment['confidence']:.2f})")
    print("-"*50)


if __name__ == "__main__":
    process_local_video("./joy.mp4")
