# ============================================================
# SCRIPT DE DEPLOIEMENT CLOUDFLARE TUNNEL
# Systeme de Verification d'Identite par Passeport
# ============================================================

Write-Host "`n========================================" -ForegroundColor Cyan
Write-Host "  DEPLOIEMENT CLOUDFLARE TUNNEL" -ForegroundColor Cyan
Write-Host "  Accessible depuis n'importe ou" -ForegroundColor Cyan
Write-Host "========================================`n" -ForegroundColor Cyan

# ============================================================
# ETAPE 1 : VERIFICATION DES PREREQUIS
# ============================================================

Write-Host "Etape 1/5 : Verification des prerequis...`n" -ForegroundColor Yellow

# Verifier Python
Write-Host "  [*] Verification de Python..." -NoNewline
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Host " ERREUR" -ForegroundColor Red
    Write-Host "`n  Python n'est pas installe !" -ForegroundColor Red
    Write-Host "  Telechargez-le depuis: https://www.python.org/downloads/" -ForegroundColor Yellow
    exit 1
}
Write-Host " OK" -ForegroundColor Green

# Verifier l'environnement virtuel
Write-Host "  [*] Verification de l'environnement virtuel..." -NoNewline
if (-not (Test-Path ".venv")) {
    Write-Host " Creation..." -ForegroundColor Yellow
    python -m venv .venv
    Write-Host "  OK - Environnement virtuel cree" -ForegroundColor Green
}
else {
    Write-Host " OK" -ForegroundColor Green
}

# Verifier main.py
Write-Host "  [*] Verification de main.py..." -NoNewline
if (-not (Test-Path "main.py")) {
    Write-Host " ERREUR" -ForegroundColor Red
    Write-Host "`n  Le fichier main.py est introuvable !" -ForegroundColor Red
    exit 1
}
Write-Host " OK" -ForegroundColor Green

# Verifier templates/index.html
Write-Host "  [*] Verification de templates/index.html..." -NoNewline
if (-not (Test-Path "templates\index.html")) {
    Write-Host " ERREUR" -ForegroundColor Red
    Write-Host "`n  Le fichier templates/index.html est introuvable !" -ForegroundColor Red
    exit 1
}
Write-Host " OK" -ForegroundColor Green

Write-Host "`nTous les prerequis sont OK !`n" -ForegroundColor Green
Start-Sleep -Seconds 1

# ============================================================
# ETAPE 2 : INSTALLATION DE CLOUDFLARED
# ============================================================

Write-Host "Etape 2/5 : Installation de Cloudflare Tunnel...`n" -ForegroundColor Yellow

$cloudflaredPath = "$env:USERPROFILE\.cloudflared\cloudflared.exe"

if (Test-Path $cloudflaredPath) {
    Write-Host "  [OK] Cloudflared deja installe" -ForegroundColor Green
}
else {
    Write-Host "  [*] Telechargement de cloudflared..." -NoNewline
    
    try {
        $url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
        New-Item -ItemType Directory -Force -Path "$env:USERPROFILE\.cloudflared" | Out-Null
        
        # Telechargement
        $ProgressPreference = 'SilentlyContinue'
        Invoke-WebRequest -Uri $url -OutFile $cloudflaredPath -UseBasicParsing
        $ProgressPreference = 'Continue'
        
        Write-Host " OK" -ForegroundColor Green
        Write-Host "  [OK] Cloudflared installe avec succes" -ForegroundColor Green
    }
    catch {
        Write-Host " ERREUR" -ForegroundColor Red
        Write-Host "`n  Impossible de telecharger cloudflared : $_" -ForegroundColor Red
        exit 1
    }
}

Start-Sleep -Seconds 1

# ============================================================
# ETAPE 3 : INSTALLATION DES DEPENDANCES PYTHON
# ============================================================

Write-Host "`nEtape 3/5 : Installation des dependances Python...`n" -ForegroundColor Yellow

# Activer l'environnement virtuel
& .\.venv\Scripts\Activate.ps1

Write-Host "  [*] Installation en cours (cela peut prendre 1-2 minutes)..." -ForegroundColor Cyan

# Installer les dependances
pip install --quiet --upgrade pip
pip install --quiet uvicorn fastapi python-multipart opencv-python dlib numpy passporteye jinja2 pytesseract
pip install --quiet uvicorn fastapi python-multipart opencv-python dlib numpy passporteye jinja2 pytesseract cryptography

Write-Host "  [OK] Toutes les dependances sont installees`n" -ForegroundColor Green
Start-Sleep -Seconds 1

# ============================================================
# ETAPE 4 : DEMARRAGE DU SERVEUR FASTAPI
# ============================================================

Write-Host "Etape 4/5 : Demarrage du serveur FastAPI...`n" -ForegroundColor Yellow

# Demarrer FastAPI en arriere-plan
Write-Host "  [*] Lancement de l'application..." -NoNewline

$job = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    & .\.venv\Scripts\Activate.ps1
    uvicorn main:app --host 127.0.0.1 --port 8000 --log-level info
} -Name "FastAPI_Server"

# Attendre que le serveur demarre
Start-Sleep -Seconds 5

# Verifier que le serveur fonctionne
try {
    $response = Invoke-WebRequest -Uri "http://localhost:8000/health" -TimeoutSec 5 -ErrorAction Stop -UseBasicParsing
    Write-Host " OK" -ForegroundColor Green
    Write-Host "  [OK] Serveur operationnel sur http://localhost:8000" -ForegroundColor Green
}
catch {
    Write-Host " ERREUR" -ForegroundColor Red
    Write-Host "`n  Le serveur n'a pas pu demarrer. Verifiez les erreurs ci-dessus." -ForegroundColor Red
    
    # Afficher les logs du job
    Receive-Job -Job $job
    Stop-Job -Job $job
    Remove-Job -Job $job
    exit 1
}

Start-Sleep -Seconds 1

# ============================================================
# ETAPE 5 : CREATION DU TUNNEL PUBLIC
# ============================================================

Write-Host "`nEtape 5/5 : Creation du tunnel public Cloudflare...`n" -ForegroundColor Yellow
Start-Sleep -Seconds 1

Write-Host "`n========================================" -ForegroundColor Green
Write-Host "   TUNNEL PUBLIC CREE AVEC SUCCES !" -ForegroundColor Green
Write-Host "========================================`n" -ForegroundColor Green

Write-Host "L'URL ci-dessous est accessible PARTOUT :" -ForegroundColor Cyan
Write-Host "  - Depuis n'importe quel telephone" -ForegroundColor White
Write-Host "  - Depuis n'importe quel ordinateur" -ForegroundColor White
Write-Host "  - Sur WiFi different ou donnees mobiles" -ForegroundColor White
Write-Host "`nHTTPS automatique (fonctionne sur mobile)" -ForegroundColor Cyan
Write-Host "Pas de limite de temps" -ForegroundColor Cyan
Write-Host "Accessible dans le monde entier`n" -ForegroundColor Cyan

Write-Host "========================================`n" -ForegroundColor Green

Write-Host "Generation de l'URL publique (patientez 10 secondes)...`n" -ForegroundColor Yellow
Start-Sleep -Seconds 2

# Lancer cloudflared tunnel
try {
    & $cloudflaredPath tunnel --url http://localhost:8000
}
catch {
    Write-Host "`nErreur lors de la creation du tunnel" -ForegroundColor Red
}
finally {
    # Nettoyage a la sortie (Ctrl+C)
    Write-Host "`n`nArret des services..." -ForegroundColor Yellow
    
    # Arreter le job FastAPI
    Get-Job -Name "FastAPI_Server" -ErrorAction SilentlyContinue | Stop-Job
    Get-Job -Name "FastAPI_Server" -ErrorAction SilentlyContinue | Remove-Job
    
    Write-Host "Tous les services ont ete arretes" -ForegroundColor Green
    Write-Host "`nAu revoir ! Merci d'avoir utilise le systeme de verification.`n" -ForegroundColor Cyan
}