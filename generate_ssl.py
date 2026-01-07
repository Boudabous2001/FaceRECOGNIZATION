"""
Génération automatique de certificat SSL pour test local
Usage: python generate_ssl.py
"""
from cryptography import x509
from cryptography.x509.oid import NameOID
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives import serialization
import datetime
import socket
import ipaddress

def get_local_ip():
    """Obtient l'adresse IP locale du PC"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # Se connecte à une adresse externe pour obtenir l'IP locale
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
    except:
        ip = '127.0.0.1'
    finally:
        s.close()
    return ip

def generate_self_signed_cert(ip_address_str):
    """Génère un certificat SSL auto-signé"""
    
    print(f"\n🔐 Génération du certificat SSL...")
    
    # Générer clé privée RSA 2048 bits
    print("   ⚙️  Génération clé privée...")
    key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
        backend=default_backend()
    )
    
    # Informations du certificat
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COUNTRY_NAME, u"TN"),
        x509.NameAttribute(NameOID.STATE_OR_PROVINCE_NAME, u"Tunis"),
        x509.NameAttribute(NameOID.LOCALITY_NAME, u"Tunis"),
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, u"Identity Verification System"),
        x509.NameAttribute(NameOID.COMMON_NAME, ip_address_str),
    ])
    
    # Créer le certificat
    print("   ⚙️  Création du certificat...")
    cert = x509.CertificateBuilder().subject_name(
        subject
    ).issuer_name(
        issuer
    ).public_key(
        key.public_key()
    ).serial_number(
        x509.random_serial_number()
    ).not_valid_before(
        datetime.datetime.utcnow()
    ).not_valid_after(
        datetime.datetime.utcnow() + datetime.timedelta(days=365)
    ).add_extension(
        x509.SubjectAlternativeName([
            x509.IPAddress(ipaddress.IPv4Address(ip_address_str)),
            x509.DNSName('localhost'),
            x509.IPAddress(ipaddress.IPv4Address('127.0.0.1')),
        ]),
        critical=False,
    ).sign(key, hashes.SHA256(), default_backend())
    
    # Sauvegarder le certificat
    print("   💾 Sauvegarde des fichiers...")
    with open("cert.pem", "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))
    
    # Sauvegarder la clé privée
    with open("key.pem", "wb") as f:
        f.write(key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption()
        ))
    
    print(f"\n✅ Certificat SSL généré avec succès !")
    print(f"📄 Fichiers créés :")
    print(f"   - cert.pem (certificat)")
    print(f"   - key.pem (clé privée)")

def main():
    print("=" * 70)
    print("🔐 GÉNÉRATION CERTIFICAT SSL POUR TEST MOBILE")
    print("=" * 70)
    
    # Obtenir IP locale
    ip = get_local_ip()
    print(f"\n🌐 Adresse IP locale détectée : {ip}")
    
    # Générer certificat
    try:
        generate_self_signed_cert(ip)
    except Exception as e:
        print(f"\n❌ Erreur lors de la génération : {e}")
        print("\nAssurez-vous d'avoir installé cryptography :")
        print("   pip install cryptography")
        return
    
    # Instructions
    print("\n" + "=" * 70)
    print("📱 INSTRUCTIONS POUR TESTER SUR MOBILE")
    print("=" * 70)
    
    print(f"\n1️⃣  Lancez le serveur :")
    print(f"   python main.py")
    
    print(f"\n2️⃣  Sur votre téléphone :")
    print(f"   - Connectez-vous au MÊME WiFi que ce PC")
    print(f"   - Ouvrez : https://{ip}:8000")
    
    print(f"\n3️⃣  Acceptez le certificat :")
    print(f"   Chrome : 'Avancé' → 'Continuer vers le site'")
    print(f"   Safari : 'Afficher les détails' → 'Consulter ce site'")
    
    print(f"\n4️⃣  Autorisez la caméra quand demandé")
    
    print("\n" + "=" * 70)
    print("⚠️  IMPORTANT")
    print("=" * 70)
    print("Ce certificat est AUTO-SIGNÉ (uniquement pour test local)")
    print("Ne PAS utiliser en production !")
    print("=" * 70)

if __name__ == "__main__":
    main()