import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from meld_dataset import MELDDataset
from sklearn.metrics import (accuracy_score, classification_report, f1_score,
                             precision_score)
from torch.utils.tensorboard import SummaryWriter
from torchvision import models as vision_models
from transformers import BertModel


class ImprovedTextEncoder(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        print("🔤 Initialisation de l'encodeur de texte amélioré...")
        
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        
        # Gel partiel de BERT - laisser les dernières couches entraînables
        for param in self.bert.parameters():
            param.requires_grad = False
        
        # Architecture améliorée avec attention
        self.attention = nn.MultiheadAttention(embed_dim=768, num_heads=8, dropout=dropout_rate)
        self.layer_norm1 = nn.LayerNorm(768)
        
        self.projection = nn.Linear(768, 128)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Utiliser les hidden states au lieu de pooler_output
        last_hidden_state = outputs.last_hidden_state  # [batch, seq_len, 768]
        
        # Self-attention pour capturer les relations importantes
        attended_output, _ = self.attention(
            last_hidden_state.transpose(0, 1),
            last_hidden_state.transpose(0, 1),
            last_hidden_state.transpose(0, 1),
            key_padding_mask=~attention_mask.bool()
        )
        attended_output = attended_output.transpose(0, 1)
        
        # Résiduel connection
        attended_output = self.layer_norm1(attended_output + last_hidden_state)
        
        # Pooling pondéré par attention_mask
        mask_expanded = attention_mask.unsqueeze(-1).expand(attended_output.size()).float()
        sum_embeddings = torch.sum(attended_output * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        
        return self.projection(mean_pooled)


class ImprovedVideoEncoder(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        print("🎬 Initialisation de l'encodeur vidéo amélioré...")
        
        self.backbone = vision_models.video.r3d_18(pretrained=True)
        
        # Gel partiel
        for param in self.backbone.parameters():
                param.requires_grad = False
        
        num_fts = self.backbone.fc.in_features
        
        # Architecture plus profonde avec attention temporelle
        self.temporal_attention = nn.MultiheadAttention(embed_dim=num_fts, num_heads=8)
        
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_fts, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128)
        )

    def forward(self, x):
        # [batch_size, frames, channels, height, width] -> [batch_size, channels, frames, height, width]
        x = x.transpose(1, 2)
        return self.backbone(x)


class ImprovedAudioEncoder(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        print("🎵 Initialisation de l'encodeur audio amélioré...")
        
        self.conv_layers = nn.Sequential(
            # Première couche convolutionnelle
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate),
            
            # Deuxième couche
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_rate),
            
            # Troisième couche
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.Sigmoid()
        )

        self.projection = nn.Sequential(
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128)
        )

    def forward(self, x):
        x = x.squeeze(1)
        
        features = self.conv_layers(x)  # [batch_size, 512, 1]
        features = features.squeeze(-1)  # [batch_size, 512]
        
        # Mécanisme d'attention
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        
        return self.projection(attended_features)


class CrossModalAttention(nn.Module):
    """Module d'attention croisée entre modalités"""
    def __init__(self, feature_dim=128):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Projections pour chaque modalité
        self.text_proj = nn.Linear(feature_dim, feature_dim)
        self.video_proj = nn.Linear(feature_dim, feature_dim)
        self.audio_proj = nn.Linear(feature_dim, feature_dim)
        
        # Attention weights
        self.attention = nn.MultiheadAttention(feature_dim, num_heads=4)
        self.layer_norm = nn.LayerNorm(feature_dim)
        
    def forward(self, text_feat, video_feat, audio_feat):
        # Projections
        text_proj = self.text_proj(text_feat)
        video_proj = self.video_proj(video_feat)
        audio_proj = self.audio_proj(audio_feat)
        
        # Stack features for attention
        features = torch.stack([text_proj, video_proj, audio_proj], dim=1)  # [batch, 3, feat_dim]
        
        # Self-attention entre modalités
        attended_features, _ = self.attention(features, features, features)
        attended_features = self.layer_norm(attended_features + features)
        
        return attended_features.mean(dim=1)  # [batch, feat_dim]


class MultimodalSentimentModel(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        print("🤖 Initialisation du modèle multimodal amélioré...")

        # Encodeurs améliorés
        self.text_encoder = ImprovedTextEncoder(dropout_rate)
        self.video_encoder = ImprovedVideoEncoder(dropout_rate)
        self.audio_encoder = ImprovedAudioEncoder(dropout_rate)
        
        # Attention croisée entre modalités
        self.cross_modal_attention = CrossModalAttention(128 )
        
        # Fusion layer plus sophistiquée
        self.fusion_layer = nn.Sequential(
            nn.Linear(128, 512),  # Features from cross-modal attention
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # Classification heads avec architecture plus profonde
        self.emotion_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 7)  # 7 emotions
        )

        self.sentiment_classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3)  # 3 sentiments
        )
        
        # Initialisation des poids
        self._initialize_weights()
        
        print("✅ Modèle multimodal initialisé avec succès!")

    def _initialize_weights(self):
        """Initialisation améliorée des poids"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                nn.init.constant_(module.bias, 0)
                nn.init.constant_(module.weight, 1.0)

    def forward(self, text_inputs, video_frames, audio_features):
        # Extraction des features par modalité
        text_features = self.text_encoder(
            text_inputs['input_ids'],
            text_inputs['attention_mask']
        )
        video_features = self.video_encoder(video_frames)
        audio_features = self.audio_encoder(audio_features)
        
        # Fusion avec attention croisée
        fused_features = self.cross_modal_attention(
            text_features, video_features, audio_features
        )
        
        # Couche de fusion finale
        fused_features = self.fusion_layer(fused_features)

        # Classifications
        emotion_output = self.emotion_classifier(fused_features)
        sentiment_output = self.sentiment_classifier(fused_features)

        return {
            'emotions': emotion_output,
            'sentiments': sentiment_output
        }


def compute_class_weights(dataset):
    """Calcul amélioré des poids de classe"""
    emotion_counts = torch.zeros(7)
    sentiment_counts = torch.zeros(3)
    skipped = 0
    total = len(dataset)

    for i in range(total):
        try:
            sample = dataset[i]
            if sample is None or sample['dialogue_id'] == -1:
                skipped += 1
                continue
                
            emotion_counts[sample['emotion_label']] += 1
            sentiment_counts[sample['sentiment_label']] += 1
        except:
            skipped += 1

    valid = total - skipped
    print(f"📊 Échantillons valides: {valid}/{total} ({valid/total*100:.1f}%)")

    # Distribution des classes
    emotion_map = {0: 'anger', 1: 'disgust', 2: 'fear', 3: 'joy', 4: 'neutral', 5: 'sadness', 6: 'surprise'}
    sentiment_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
    
    print("\n🎭 Distribution des émotions:")
    for i, count in enumerate(emotion_counts):
        if count > 0:
            print(f"   {emotion_map[i]}: {int(count)} ({count/valid*100:.1f}%)")

    print("\n💭 Distribution des sentiments:")
    for i, count in enumerate(sentiment_counts):
        if count > 0:
            print(f"   {sentiment_map[i]}: {int(count)} ({count/valid*100:.1f}%)")

    # Calcul des poids avec smoothing
    emotion_weights = 1.0 / emotion_counts
    sentiment_weights = 1.0 / sentiment_counts

    # Normalisation des poids
    emotion_weights = emotion_weights / emotion_weights.sum()
    sentiment_weights = sentiment_weights / sentiment_weights.sum()
    
    return emotion_weights, sentiment_weights


class ImprovedMultimodalTrainer:
    def __init__(self, model, train_loader, val_loader, save_dir=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Configuration des chemins de sauvegarde
        self.save_dir = save_dir or "/opt/ml/model"
        os.makedirs(self.save_dir, exist_ok=True)
        
        # Configuration TensorBoard avec nom unique
        self.run_name = f"multimodal_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        tensorboard_base = '/opt/ml/output/tensorboard' if 'SM_MODEL_DIR' in os.environ else 'runs'
        self.log_dir = os.path.join(tensorboard_base, self.run_name)
        os.makedirs(self.log_dir, exist_ok=True)
        
        self.writer = SummaryWriter(log_dir=self.log_dir)
        self.global_step = 0
        
        print(f"📝 Logs TensorBoard sauvegardés dans: {self.log_dir}")
        print(f"💾 Modèles sauvegardés dans: {self.save_dir}")

        # Statistiques des datasets
        train_size = len(train_loader.dataset)
        val_size = len(val_loader.dataset)
        print(f"\n📊 Tailles des datasets:")
        print(f"   🏋️  Entraînement: {train_size:,} échantillons")
        print(f"   🔍 Validation: {val_size:,} échantillons")
        print(f"   📦 Batches par époque: {len(train_loader):,}")

        # Optimiseur avec learning rates différenciés
        self.optimizer = torch.optim.AdamW([
            {'params': model.text_encoder.parameters(), 'lr': 8e-6},
            {'params': model.video_encoder.parameters(), 'lr': 8e-5},
            {'params': model.audio_encoder.parameters(), 'lr': 8e-5},
            {'params': model.cross_modal_attention.parameters(), 'lr': 1e-4},
            {'params': model.fusion_layer.parameters(), 'lr': 5e-4},
            {'params': model.emotion_classifier.parameters(), 'lr': 5e-4},
            {'params': model.sentiment_classifier.parameters(), 'lr': 5e-4}
        ], weight_decay=1e-5)

        # Scheduler plus sophistiqué
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=5, T_mult=2, eta_min=1e-7
        )

        # Calcul des poids de classe
        print("\n⚖️  Calcul des poids de classe...")
        emotion_weights, sentiment_weights = compute_class_weights(train_loader.dataset)
        
        device = next(model.parameters()).device
        self.emotion_weights = emotion_weights.to(device)
        self.sentiment_weights = sentiment_weights.to(device)

        # Loss functions avec label smoothing adaptatif
        self.emotion_criterion = nn.CrossEntropyLoss(
            label_smoothing=0.05,
            weight=self.emotion_weights
        )
        self.sentiment_criterion = nn.CrossEntropyLoss(
            label_smoothing=0.05,
            weight=self.sentiment_weights
        )
        
        # Tracking des métriques
        self.metrics_history = defaultdict(list)
        self.best_val_metrics = {'emotion_f1': 0, 'sentiment_f1': 0, 'combined_score': 0}

    def log_metrics(self, losses, metrics=None, phase="train", epoch=None):
        """Logging amélioré des métriques"""
        prefix = f"{phase}"
        
        # Log des losses
        for loss_name, loss_value in losses.items():
            self.writer.add_scalar(f'loss/{loss_name}/{phase}', loss_value, self.global_step)
        
        # Log des métriques si disponibles
        if metrics:
            for metric_name, metric_value in metrics.items():
                self.writer.add_scalar(f'metrics/{metric_name}/{phase}', metric_value, self.global_step)
                
        # Log des learning rates
        if phase == "train":
            for i, param_group in enumerate(self.optimizer.param_groups):
                self.writer.add_scalar(f'learning_rate/group_{i}', param_group['lr'], self.global_step)
        
        # Sauvegarde dans l'historique
        if epoch is not None:
            for key, value in losses.items():
                self.metrics_history[f"{phase}_{key}"].append(value)
            if metrics:
                for key, value in metrics.items():
                    self.metrics_history[f"{phase}_{key}"].append(value)

    def train_epoch(self, epoch):
        """Entraînement d'une époque avec logging amélioré"""
        print(f"\n🚀 ÉPOQUE {epoch+1} - ENTRAÎNEMENT")
        print("=" * 60)
        
        self.model.train()
        running_losses = {'total': 0, 'emotion': 0, 'sentiment': 0}
        valid_batches = 0
        
        for batch_idx, batch in enumerate(self.train_loader):
            if batch is None:
                continue
                
            device = next(self.model.parameters()).device
            
            # Préparation des données
            text_inputs = {
                'input_ids': batch['text_inputs']['input_ids'].to(device),
                'attention_mask': batch['text_inputs']['attention_mask'].to(device)
            }
            video_frames = batch['video_frames'].to(device)
            audio_features = batch['audio_features'].to(device)
            emotion_labels = batch['emotion_label'].to(device)
            sentiment_labels = batch['sentiment_label'].to(device)

            # Zero gradient
            self.optimizer.zero_grad()

            # Forward pass
            outputs = self.model(text_inputs, video_frames, audio_features)

            # Calcul des losses
            emotion_loss = self.emotion_criterion(outputs["emotions"], emotion_labels)
            sentiment_loss = self.sentiment_criterion(outputs["sentiments"], sentiment_labels)
            total_loss = emotion_loss + sentiment_loss

            # Backward pass
            total_loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()

            # Accumulation des losses
            running_losses['total'] += total_loss.item()
            running_losses['emotion'] += emotion_loss.item()
            running_losses['sentiment'] += sentiment_loss.item()
            
            self.log_metrics({
                'total': total_loss.item(),
                'emotion': emotion_loss.item(),
                'sentiment': sentiment_loss.item()
            })
            
            valid_batches += 1
            self.global_step += 1
            
            # Logging périodique
            if batch_idx % 50 == 0:
                current_losses = {k: v/valid_batches for k, v in running_losses.items()}
                print(f"   {batch_idx}/{len(self.train_loader)} | "
                      f"Loss: {current_losses['total']:.4f} | "
                      f"Emotion: {current_losses['emotion']:.4f} | "
                      f"Sentiment: {current_losses['sentiment']:.4f}")

        # Moyennes finales
        avg_losses = {k: v/valid_batches for k, v in running_losses.items()}
        
        # Step du scheduler
        self.scheduler.step()
        
        return avg_losses

    def evaluate(self, data_loader, phase="val", epoch=None):
        """Évaluation avec métriques complètes"""
        print(f"\n🔍 ÉVALUATION {phase.upper()}")
        print("-" * 30)
        
        self.model.eval()
        running_losses = {'total': 0, 'emotion': 0, 'sentiment': 0}
        
        all_emotion_preds, all_emotion_labels = [], []
        all_sentiment_preds, all_sentiment_labels = [], []
        valid_batches = 0

        with torch.inference_mode():
            for batch in data_loader:
                if batch is None:
                    continue
                    
                device = next(self.model.parameters()).device
                
                text_inputs = {
                    'input_ids': batch['text_inputs']['input_ids'].to(device),
                    'attention_mask': batch['text_inputs']['attention_mask'].to(device)
                }
                video_frames = batch['video_frames'].to(device)
                audio_features = batch['audio_features'].to(device)
                emotion_labels = batch['emotion_label'].to(device)
                sentiment_labels = batch['sentiment_label'].to(device)

                outputs = self.model(text_inputs, video_frames, audio_features)

                # Calcul des losses
                emotion_loss = self.emotion_criterion(outputs["emotions"], emotion_labels)
                sentiment_loss = self.sentiment_criterion(outputs["sentiments"], sentiment_labels)
                total_loss = emotion_loss + sentiment_loss

                # Prédictions
                emotion_preds = outputs["emotions"].argmax(dim=1)
                sentiment_preds = outputs["sentiments"].argmax(dim=1)

                # Accumulation
                all_emotion_preds.extend(emotion_preds.cpu().numpy())
                all_emotion_labels.extend(emotion_labels.cpu().numpy())
                all_sentiment_preds.extend(sentiment_preds.cpu().numpy())
                all_sentiment_labels.extend(sentiment_labels.cpu().numpy())

                running_losses['total'] += total_loss.item()
                running_losses['emotion'] += emotion_loss.item()
                running_losses['sentiment'] += sentiment_loss.item()
                valid_batches += 1

        # Moyennes des losses
        avg_losses = {k: v/valid_batches for k, v in running_losses.items()}

        # Calcul des métriques détaillées
        metrics = {
            'emotion_accuracy': accuracy_score(all_emotion_labels, all_emotion_preds),
            'emotion_precision': precision_score(all_emotion_labels, all_emotion_preds, average='weighted', zero_division=0),
            'emotion_f1': f1_score(all_emotion_labels, all_emotion_preds, average='weighted', zero_division=0),
            'sentiment_accuracy': accuracy_score(all_sentiment_labels, all_sentiment_preds),
            'sentiment_precision': precision_score(all_sentiment_labels, all_sentiment_preds, average='weighted', zero_division=0),
            'sentiment_f1': f1_score(all_sentiment_labels, all_sentiment_preds, average='weighted', zero_division=0),
        }
        
        
        # Score combiné pour la sélection du meilleur modèle
        metrics['combined_score'] = (metrics['emotion_f1'] + metrics['sentiment_f1']) / 2

        # Affichage des résultats
        print(f"📊 Résultats {phase.upper()}:")
        print(f"   💔 Loss total: {avg_losses['total']:.4f}")
        print(f"   🎭 Émotions - Acc: {metrics['emotion_accuracy']:.3f}, F1: {metrics['emotion_f1']:.3f}")
        print(f"   💭 Sentiments - Acc: {metrics['sentiment_accuracy']:.3f}, F1: {metrics['sentiment_f1']:.3f}")
        print(f"   🏆 Score combiné: {metrics['combined_score']:.3f}")

        # Logging
        self.log_metrics(avg_losses, metrics, phase, epoch)

        return avg_losses, metrics
    
    def save_checkpoint(self, epoch, metrics, is_best=False):
        """Sauvegarde complète avec métriques"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'run_name': self.run_name,
            'best_metrics': self.best_val_metrics
        }
        
        # Sauvegarde du checkpoint courant
        checkpoint_path = os.path.join(self.save_dir, f'checkpoint_epoch_{epoch+1}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Sauvegarde du meilleur modèle
        if is_best:
            best_model_path = os.path.join(self.save_dir, 'model.pth')
            torch.save(self.model.state_dict(), best_model_path)
            print(f"🏆 Nouveau meilleur modèle sauvegardé! Score: {metrics.get('combined_score', 0):.3f}")
        
    def save_final_metrics(self):
        """Sauvegarde finale des métriques au format JSON"""
        final_metrics = {
            'run_name': self.run_name,
            'training_completed': True,
            'best_metrics': self.best_val_metrics,
            'metrics_history': dict(self.metrics_history),
            'tensorboard_log_dir': self.log_dir,
            'model_save_dir': self.save_dir,
            'timestamp': datetime.now().isoformat()
        }
        
        metrics_path = os.path.join(self.save_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(final_metrics, f, indent=2, default=str)
        
        print(f"💾 Métriques finales sauvegardées dans: {metrics_path}")
        return final_metrics
    

if __name__ == "__main__":
    dataset = MELDDataset(
        '../dataset/train/train_sent_emo.csv', '../dataset/train/train_splits')

    sample = dataset[10]

    model = MultimodalSentimentModel()
    model.eval()

    text_inputs = {
        'input_ids': sample['text_inputs']['input_ids'].unsqueeze(0),
        'attention_mask': sample['text_inputs']['attention_mask'].unsqueeze(0)
    }
    video_frames = sample['video_frames'].unsqueeze(0)
    audio_features = sample['audio_features'].unsqueeze(0)

    with torch.inference_mode():
        outputs = model(text_inputs, video_frames, audio_features)

        emotion_probs = torch.softmax(outputs['emotions'], dim=1)[0]
        sentiment_probs = torch.softmax(outputs['sentiments'], dim=1)[0]

    emotion_map = {
        0: 'anger', 1: 'disgust', 2: 'fear', 3: 'joy', 4: 'neutral', 5: 'sadness', 6: 'surprise'
    }

    sentiment_map = {
        0: 'negative', 1: 'neutral', 2: 'positive'
    }

    for i, prob in enumerate(emotion_probs):
        print(f"{emotion_map[i]}: {prob:.2f}")

    for i, prob in enumerate(sentiment_probs):
        print(f"{sentiment_map[i]}: {prob:.2f}")

    print("Predictions for utterance")