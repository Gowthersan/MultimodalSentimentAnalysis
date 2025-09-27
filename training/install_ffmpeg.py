import os
import subprocess
import sys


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