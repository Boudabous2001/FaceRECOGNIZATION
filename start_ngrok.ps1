# Script de déploiement avec ngrok (accès Internet)
Write-Host "🌍 DÉPLOIEMENT INTERNET avec NGROK" -ForegroundColor Cyan
Write-Host ""

# Vérifier si ngrok est installé
$ngrokPath = "ngrok.exe"
$ngrokInstalled = $false

try {
    $null = & $ngrokPath --version 2>$null
    $ngrokInstalled = $true
    Write-Host "✓ ngrok déjà installé" -ForegroundColor Green
} catch {
    Write-Host "❌ ngrok non installé" -ForegroundColor Red
}

if (-not $ngrokInstalled) {
    Write-Host ""
    Write-Host "📥 Installation de ngrok..." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "⚠️ ÉTAPES MANUELLES:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "1. Va sur: https://ngrok.com/download" -ForegroundColor White
    Write-Host "2. Télécharge ngrok pour Windows" -ForegroundColor White
    Write-Host "3. Extrais ngrok.exe dans:" -ForegroundColor White
    Write-Host "   C:\easy_facial_recognition\" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "4. Crée un compte gratuit sur https://ngrok.com" -ForegroundColor White
    Write-Host "5. Copie ton authtoken" -ForegroundColor White
    Write-Host "6. Exécute: .\ngrok.exe config add-authtoken TON_TOKEN" -ForegroundColor White
    Write-Host ""
    Write-Host "7. Relance ce script" -ForegroundColor White
    Write-Host ""
    Read-Host "Appuyez sur Entrée pour fermer"
    exit
}

Write-Host ""
Write-Host "🚀 Démarrage du serveur local..." -ForegroundColor Yellow

# Démarrer uvicorn en arrière-plan
$job = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    & .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
}

Write-Host "✓ Serveur local démarré (port 8000)" -ForegroundColor Green
Write-Host ""

# Attendre que le serveur démarre
Start-Sleep -Seconds 3

Write-Host "🌐 Création du tunnel ngrok..." -ForegroundColor Yellow
Write-Host ""

# Démarrer ngrok
& .\ngrok.exe http 8000

# Cleanup
Write-Host ""
Write-Host "Arrêt du serveur..." -ForegroundColor Yellow
Stop-Job -Job $job
Remove-Job -Job $job