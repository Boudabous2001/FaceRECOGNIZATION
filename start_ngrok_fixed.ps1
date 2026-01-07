# Script de deploiement avec ngrok (acces Internet)
Write-Host "DEPLOIEMENT INTERNET avec NGROK" -ForegroundColor Cyan
Write-Host ""

# Verifier si ngrok est installe
$ngrokPath = "ngrok.exe"
$ngrokInstalled = $false

if (Test-Path $ngrokPath) {
    try {
        $version = & $ngrokPath --version 2>&1
        $ngrokInstalled = $true
        Write-Host "ngrok deja installe" -ForegroundColor Green
    } catch {
        $ngrokInstalled = $false
    }
}

if (-not $ngrokInstalled) {
    Write-Host ""
    Write-Host "ngrok non installe" -ForegroundColor Red
    Write-Host ""
    Write-Host "ETAPES MANUELLES:" -ForegroundColor Yellow
    Write-Host ""
    Write-Host "1. Va sur: https://ngrok.com/download" -ForegroundColor White
    Write-Host "2. Telecharge ngrok pour Windows" -ForegroundColor White
    Write-Host "3. Extrais ngrok.exe dans:" -ForegroundColor White
    Write-Host "   C:\easy_facial_recognition\" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "4. Cree un compte gratuit sur https://ngrok.com" -ForegroundColor White
    Write-Host "5. Copie ton authtoken" -ForegroundColor White
    Write-Host "6. Execute: .\ngrok.exe config add-authtoken TON_TOKEN" -ForegroundColor White
    Write-Host ""
    Write-Host "7. Relance ce script" -ForegroundColor White
    Write-Host ""
    Read-Host "Appuyez sur Entree pour fermer"
    exit
}

Write-Host ""
Write-Host "Demarrage du serveur local..." -ForegroundColor Yellow

# Demarrer uvicorn en arriere-plan
$job = Start-Job -ScriptBlock {
    Set-Location $using:PWD
    & .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
}

Write-Host "Serveur local demarre (port 8000)" -ForegroundColor Green
Write-Host ""

# Attendre que le serveur demarre
Start-Sleep -Seconds 3

Write-Host "Creation du tunnel ngrok..." -ForegroundColor Yellow
Write-Host ""
Write-Host "IMPORTANT: Le lien HTTPS apparaitra ci-dessous" -ForegroundColor Cyan
Write-Host "Envoie ce lien a ton maitre par WhatsApp!" -ForegroundColor Cyan
Write-Host ""

# Demarrer ngrok
& .\ngrok.exe http 8000

# Cleanup
Write-Host ""
Write-Host "Arret du serveur..." -ForegroundColor Yellow
Stop-Job -Job $job
Remove-Job -Job $job
