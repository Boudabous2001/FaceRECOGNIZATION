# Script HTTPS simple pour test mobile
Write-Host "🔐 CONFIGURATION HTTPS POUR TEST MOBILE" -ForegroundColor Cyan
Write-Host ""

# Obtenir IP locale
$localIP = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object {$_.IPAddress -like "192.168.*" -or $_.IPAddress -like "10.*"}).IPAddress | Select-Object -First 1

if (-not $localIP) {
    Write-Host "❌ Impossible de trouver l'adresse IP locale" -ForegroundColor Red
    Read-Host "Appuyez sur Entrée pour fermer"
    exit
}

Write-Host "📡 Adresse IP locale: $localIP" -ForegroundColor Green
Write-Host ""

# Installer pyOpenSSL si nécessaire
Write-Host "🔑 Installation des dépendances..." -ForegroundColor Yellow
pip install pyopenssl --quiet

# Créer script Python de génération de certificat
$certScript = @"
from OpenSSL import crypto
import os

# Générer clé
key = crypto.PKey()
key.generate_key(crypto.TYPE_RSA, 2048)

# Générer certificat
cert = crypto.X509()
cert.get_subject().CN = '$localIP'
cert.set_serial_number(1000)
cert.gmtime_adj_notBefore(0)
cert.gmtime_adj_notAfter(365*24*60*60)
cert.set_issuer(cert.get_subject())
cert.set_pubkey(key)
cert.sign(key, 'sha256')

# Sauvegarder
with open('cert.pem', 'wb') as f:
    f.write(crypto.dump_certificate(crypto.FILETYPE_PEM, cert))
with open('key.pem', 'wb') as f:
    f.write(crypto.dump_privatekey(crypto.FILETYPE_PEM, key))

print('✓ Certificat généré')
"@

$certScript | Out-File -FilePath "_gen_cert.py" -Encoding UTF8
python _gen_cert.py
Remove-Item "_gen_cert.py" -ErrorAction SilentlyContinue

Write-Host ""
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""
Write-Host "✅ SERVEUR PRÊT" -ForegroundColor Green
Write-Host ""
Write-Host "📱 LIEN À ENVOYER À TON MAÎTRE:" -ForegroundColor Yellow
Write-Host ""
Write-Host "      https://$localIP`:8000" -ForegroundColor Cyan -BackgroundColor Black
Write-Host ""
Write-Host "⚠️ IMPORTANT:" -ForegroundColor Yellow
Write-Host "   1. Même Wi-Fi obligatoire" -ForegroundColor White
Write-Host "   2. Accepter l'avertissement de sécurité (normal)" -ForegroundColor White
Write-Host ""
Write-Host "=" -NoNewline -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""

# Ouvrir pare-feu
Write-Host "🛡️ Configuration pare-feu..." -ForegroundColor Yellow
try {
    netsh advfirewall firewall add rule name="Python HTTPS" dir=in action=allow protocol=TCP localport=8000 2>$null
    Write-Host "✓ Pare-feu configuré" -ForegroundColor Green
} catch {
    Write-Host "⚠️ Pare-feu non configuré (nécessite admin)" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "🚀 Démarrage du serveur..." -ForegroundColor Green
Write-Host ""

# Lancer uvicorn avec HTTPS
uvicorn main:app --host 0.0.0.0 --port 8000 --ssl-keyfile key.pem --ssl-certfile cert.pem --reload