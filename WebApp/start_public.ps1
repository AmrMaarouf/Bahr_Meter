# Start وزن البحور Dual-Screen WebApp + Instructions for Cross-Network HTTPS Tunnel
param(
    [int]$Port = 8080
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

Write-Host "==========================================================" -ForegroundColor Yellow
Write-Host "  Wazn Al-Buhur (Bor'i) Dual-Screen Web Application  " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Yellow
Write-Host "Local URLs:"
Write-Host "  Launcher  : http://localhost:$Port/"
Write-Host "  Dashboard : http://localhost:$Port/dashboard"
Write-Host "  Phone     : http://localhost:$Port/phone"
Write-Host ""
Write-Host "To connect your Phone on ANY network (4G/5G/other Wi-Fi) with HTTPS mic access:" -ForegroundColor Green
Write-Host "  1) Install cloudflared (once):  winget install --id Cloudflare.cloudflared"
Write-Host "  2) In a second terminal run:    cloudflared tunnel --url http://localhost:$Port"
Write-Host "  3) Open the https://*.trycloudflare.com/phone URL on your mobile!"
Write-Host "  (Optional) Set your AWS key first:  `$env:BAHR_API_KEY='YOUR_KEY'"
Write-Host "==========================================================" -ForegroundColor Yellow

$env:PORT = "$Port"
python "$scriptDir\server.py"
