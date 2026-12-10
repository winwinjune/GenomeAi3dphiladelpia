# SCOPE를 인터넷 주소(Tailscale Funnel)로 여는 실행 스크립트. Claude, 2026-12-03.
# 실행:  powershell -ExecutionPolicy Bypass -File work\start_scope_public.ps1
# 끄기:  이 창에서 Ctrl+C 를 누르면 서버와 공개 주소가 함께 닫힌다.
# 서버는 여전히 127.0.0.1 에서만 듣고, Tailscale 이 https 주소로 받은 요청만 넘겨준다.
$ErrorActionPreference = "Stop"
$ts = "C:\Program Files\Tailscale\tailscale.exe"
$py = "C:\Users\sdfg0\anaconda3\envs\chromosome\python.exe"
$root = Split-Path -Parent $PSScriptRoot

$name = ((& $ts status --json | ConvertFrom-Json).Self.DNSName).TrimEnd(".")
$env:SCOPE_PUBLIC_ORIGIN = "https://$name"
Write-Host "공개 주소: $env:SCOPE_PUBLIC_ORIGIN"

& $ts funnel --bg 8765
try {
    Set-Location $root
    & $py work/serve_philadelphia_screening.py
} finally {
    & $ts funnel --https=443 off
    Write-Host "공개 주소를 닫았습니다."
}
