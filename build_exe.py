import subprocess
import shutil
import glob
import os
import sys

EXE_NAME = "Assistant Procedures"
ICON = "logodef.ico"
LAUNCHER = "launcher.py"


def clean_folders():
    """Supprime les dossiers/fichiers temporaires de PyInstaller."""
    print("\n🧹 Nettoyage en cours...")

    # Supprimer build/
    if os.path.exists("build"):
        shutil.rmtree("build")
        print("  ✓ build/ supprimé")

    # Supprimer les fichiers .spec
    for spec in glob.glob("*.spec"):
        os.remove(spec)
        print(f"  ✓ {spec} supprimé")

    # Supprimer __pycache__ récursivement
    for root, dirs, _ in os.walk("."):
        if "__pycache__" in dirs:
            pycache = os.path.join(root, "__pycache__")
            shutil.rmtree(pycache)
            print(f"  ✓ {pycache}/ supprimé")

    # Déplacer l'exe de dist/ vers la racine, puis supprimer dist/
    exe_source = os.path.join("dist", f"{EXE_NAME}.exe")
    exe_dest = f"{EXE_NAME}.exe"

    if os.path.exists(exe_source):
        if os.path.exists(exe_dest):
            os.remove(exe_dest)
        shutil.move(exe_source, exe_dest)
        print(f"  ✓ Exe déplacé : {exe_dest}")

    if os.path.exists("dist"):
        shutil.rmtree("dist")
        print("  ✓ dist/ supprimé")

    print("✅ Nettoyage terminé.\n")


def main():
    print(f"=== Build {EXE_NAME}.exe ===\n")

    # Vérifier que l'icône existe
    if not os.path.exists(ICON):
        print(f"❌ Icône introuvable : {ICON}")
        sys.exit(1)

    # Vérifier que launcher.py existe
    if not os.path.exists(LAUNCHER):
        print(f"❌ Launcher introuvable : {LAUNCHER}")
        sys.exit(1)

    # Commande PyInstaller
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconsole",
        "--onefile",
        "--name", EXE_NAME,
        f"--icon={ICON}",
        "--exclude-module", "tkinter",
        "--exclude-module", "unittest",
        LAUNCHER
    ]

    print("🔨 Lancement du build...\n")
    result = subprocess.run(cmd)
    
    if result.returncode != 0:
        print("❌ Échec du build PyInstaller")
        sys.exit(1)

    # Nettoyer après build
    clean_folders()

    print(f"🎉 {EXE_NAME}.exe est prêt !")
    print(f"📁 Emplacement : {os.path.abspath(f'{EXE_NAME}.exe')}")


if __name__ == "__main__":
    main()