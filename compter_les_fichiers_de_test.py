import os
from pathlib import Path


def compter_fichiers_mp4(dossier):
    """
    Compte le nombre total de fichiers et le nombre de fichiers MP4 dans un dossier.
    
    Args:
        dossier (str): Chemin vers le dossier à analyser.
    
    Returns:
        tuple: (nombre_total_fichiers, nombre_fichiers_mp4)
    """
    try:
        # Nettoyer et convertir en chemin absolu
        dossier = str(dossier).strip()
        if dossier.startswith(('"', "'")) and dossier.endswith(('"', "'")):
            dossier = dossier[1:-1]
        
        chemin_absolu = Path(dossier).resolve()
        
        # Vérifications
        if not chemin_absolu.exists():
            return 0, 0  # Retourne 0 si le dossier n'existe pas
        
        if not chemin_absolu.is_dir():
            return 0, 0  # Retourne 0 si ce n'est pas un dossier
        
        # Compter les fichiers
        total_fichiers = 0
        nombre_mp4 = 0
        
        for element in os.listdir(chemin_absolu):
            chemin_element = chemin_absolu / element
            
            if chemin_element.is_file():
                total_fichiers += 1
                if element.lower().endswith('.mp4'):
                    nombre_mp4 += 1
        
        return total_fichiers, nombre_mp4
        
    except Exception as e:
        print(f"Erreur lors de l'analyse: {e}")
        return 0, 0

# Utilisation simple
if __name__ == "__main__":
    dossier_cible = input("Entrez le chemin du dossier : ").strip()
    
    total, mp4_count = compter_fichiers_mp4(dossier_cible)
    
    print(f"Nombre total de fichiers : {total}")
    print(f"Nombre de fichiers MP4 : {mp4_count}")