import torch
import torch.nn as nn
from torchvision import models as vision_models
from transformers import BertModel, BertConfig


class OptimizedTextEncoder(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        print("🔤 Initialisation de l'encodeur de texte optimisé...")
        
        # Charger BERT avec configuration pour réduire la mémoire
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        
        # Gel correct des couches BERT - seulement les 4 dernières couches entraînables
        for i, layer in enumerate(self.bert.encoder.layer):
            if i < 8:  # Geler les 8 premières couches sur 12
                for param in layer.parameters():
                    param.requires_grad = False
        
        # Architecture simplifiée
        self.projection = nn.Sequential(
            nn.Linear(768, 128),  # Réduction directe
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),   # Features finales plus petites
            nn.LayerNorm(64),
            nn.ReLU()
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Utiliser le pooling moyen simple
        last_hidden_state = outputs.last_hidden_state
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
        sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        
        return self.projection(mean_pooled)


class OptimizedVideoEncoder(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
        print("🎬 Initialisation de l'encodeur vidéo optimisé...")
        
        # Utiliser un backbone plus léger
        self.backbone = vision_models.video.r2d_18(pretrained=True)
        
        # Gel partiel du backbone
        for param in self.backbone.stem.parameters():
            param.requires_grad = False
        for param in self.backbone.layer1.parameters():
            param.requires_grad = False
        
        num_fts = self.backbone.fc.in_features
        
        # Projection simplifiée
        self.backbone.fc = nn.Sequential(
            nn.Linear(num_fts, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64)
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        return self.backbone(x)


class OptimizedAudioEncoder(nn.Module):
    def __init__(self, dropout_rate=0.3):
        super().__init__()
