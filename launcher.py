import ctypes
import os
import shutil
import subprocess
import sys
import urllib.request
import webbrowser

# Le nom de domaine et le port souhaités
DOMAIN_NAME = "AssistantProcedure.mg"
SERVER_IP = "192.168.88.172"  # Mettez l'IP fixe réelle de votre mini-serveur
SERVER_URL = f"http://{DOMAIN_NAME}:8501"

HOSTS_PATH = r"C:\Windows\System32\drivers\etc\hosts"


def is_admin():
    """Vérifie si le script s'exécute en mode Administrateur."""
    try:
        return ctypes.windll.shell32.IsUserAnAdmin()
    except:
        return False


def setup_hosts_entry():
    """Ajoute automatiquement le nom de domaine dans le fichier hosts si besoin."""
    entry = f"{SERVER_IP}\t{DOMAIN_NAME}"
    try:
        with open(HOSTS_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        # Si l'entrée n'existe pas encore, on l'ajoute
        if DOMAIN_NAME not in content:
            with open(HOSTS_PATH, "a", encoding="utf-8") as f:
                f.write(f"\n{entry}\n")
    except Exception:
        pass  # Évite de bloquer si l'écriture échoue


def show_error_dialog():
    """Affiche une boîte d'erreur native Windows épurée."""
    clean_message = (
        "Impossible de se connecter à l'Assistant Procédures.\n\n"
        "Vérifiez que vous êtes bien connecté au réseau de l'entreprise "
        "et que le serveur est allumé."
    )
    ctypes.windll.user32.MessageBoxW(0, clean_message, "Serveur indisponible", 0x0 | 0x10)


def check_server(url):
    """Vérifie si le serveur est joignable."""
    try:
        urllib.request.urlopen(url, timeout=3)
        return True
    except Exception:
        return False


def open_app(url):
    """Ouvre en mode App autonome."""
    if shutil.which("msedge"):
        subprocess.Popen(f'msedge --app="{url}"')
        return
    if shutil.which("chrome"):
        subprocess.Popen(f'chrome --app="{url}"')
        return
    webbrowser.open(url)


if __name__ == "__main__":
    # 1. Si on n'est pas admin, on relance le launcher en demandant l'élévation des privilèges (une seule fois)
    if not is_admin():
        ctypes.windll.shell32.ShellExecuteW(
            None, "runas", sys.executable, " ".join(sys.argv), None, 1
        )
        sys.exit(0)

    # 2. Configuration automatique du nom de domaine local
    setup_hosts_entry()

    # 3. Vérification et lancement de l'application
    if check_server(SERVER_URL):
        open_app(SERVER_URL)
    else:
        show_error_dialog()
        sys.exit(1)