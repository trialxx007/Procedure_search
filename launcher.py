import ctypes
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import webbrowser

# ============================================================
# CONFIGURATION — À ADAPTER SELON L'ENTREPRISE
# ============================================================
DOMAIN_NAME = "AssistantProcedure.mg"
# Plusieurs IPs possibles (ordre de priorité)
# Laissez vide [] pour une découverte automatique (plus lent)
SERVER_IPS = ["192.168.88.172"]  # Ajoutez d'autres IPs fixes si vous en avez

HOSTS_PATH = r"C:\Windows\System32\drivers\etc\hosts"
SERVER_URL = f"http://{DOMAIN_NAME}:8501"


def is_admin():
    """Vérifie si le script s'exécute en mode Administrateur."""
    try:
        return ctypes.windll.shell32.IsUserAnAdmin()
    except Exception:
        return False


def find_working_server():
    """
    Teste chaque IP candidate et retourne la première qui répond.
    Si aucune IP fixe ne répond, tente une découverte réseau (dernier recours).
    """
    # 1. Tester les IPs configurées
    for ip in SERVER_IPS:
        test_url = f"http://{ip}:8501"
        try:
            urllib.request.urlopen(test_url, timeout=2)
            return ip
        except Exception:
            continue

    # 2. Découverte réseau (scan local rapide sur 192.168.88.x)
    # ⚠️ Peut être bloqué par l'antivirus ou le firewall
    import socket
    for i in range(1, 255):
        ip = f"192.168.88.{i}"
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(0.3)
            result = sock.connect_ex((ip, 8501))
            sock.close()
            if result == 0:
                # Port 8501 ouvert, vérifions que c'est bien Streamlit
                try:
                    urllib.request.urlopen(f"http://{ip}:8501", timeout=2)
                    return ip
                except Exception:
                    continue
        except Exception:
            continue

    return None


def setup_hosts_entry(target_ip):
    """
    Ajoute ou met à jour l'entrée dans le fichier hosts.
    Supprime l'ancienne entrée si l'IP a changé.
    """
    entry = f"{target_ip}\t{DOMAIN_NAME}"
    pattern = re.compile(rf"^\s*\d+\.\d+\.\d+\.\d+\s+{re.escape(DOMAIN_NAME)}\s*$", re.MULTILINE)

    try:
        with open(HOSTS_PATH, "r", encoding="utf-8") as f:
            content = f.read()

        # Supprimer l'ancienne entrée si elle existe (même IP différente)
        new_content = pattern.sub("", content)

        # Ajouter la nouvelle entrée
        new_content = new_content.rstrip() + f"\n\n{entry}\n"

        with open(HOSTS_PATH, "w", encoding="utf-8") as f:
            f.write(new_content)

        return True
    except PermissionError:
        return False
    except Exception as e:
        print(f"Erreur hosts: {e}")
        return False


def show_error_dialog():
    """Affiche une boîte d'erreur native Windows."""
    message = (
        "Impossible de se connecter à l'Assistant Procédures.\n\n"
        "Vérifiez que :\n"
        "• Vous êtes sur le réseau de l'entreprise\n"
        "• Le serveur est allumé et Docker tourne\n"
        "• Votre connexion réseau est active"
    )
    ctypes.windll.user32.MessageBoxW(0, message, "Serveur indisponible", 0x0 | 0x10)


def check_server(url):
    """Vérifie si le serveur est joignable."""
    try:
        urllib.request.urlopen(url, timeout=4)
        return True
    except Exception:
        return False


def open_app(url):
    """Ouvre le navigateur en mode App."""
    if shutil.which("msedge"):
        subprocess.Popen(["msedge", f"--app={url}"])
        return
    if shutil.which("chrome"):
        subprocess.Popen(["chrome", f"--app={url}"])
        return
    webbrowser.open(url)


if __name__ == "__main__":
    # 1. Élévation admin (obligatoire pour modifier hosts)
    if not is_admin():
        ctypes.windll.shell32.ShellExecuteW(
            None, "runas", sys.executable, " ".join(sys.argv), None, 1
        )
        sys.exit(0)

    # 2. Trouver le serveur actif
    working_ip = find_working_server()

    if working_ip is None:
        show_error_dialog()
        sys.exit(1)

    # 3. Mettre à jour le hosts (même si l'IP a changé)
    if not setup_hosts_entry(working_ip):
        # Échec silencieux — on tente quand même avec l'IP directe
        SERVER_URL = f"http://{working_ip}:8501"

    # 4. Vérification finale et lancement
    if check_server(SERVER_URL):
        open_app(SERVER_URL)
    else:
        # Fallback : ouvrir directement sur IP si le domaine ne marche pas
        fallback_url = f"http://{working_ip}:8501"
        if check_server(fallback_url):
            open_app(fallback_url)
        else:
            show_error_dialog()
            sys.exit(1)