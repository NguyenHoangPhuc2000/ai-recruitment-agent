<#
crawl_batches.ps1 — crawl job theo lô rồi nạp DB (Postgres + Qdrant + trích kỹ năng), chạy lâu không cần trông.

CHẠY (PowerShell, từ thư mục gốc repo; Postgres, Qdrant, Ollama phải đang chạy):
  powershell -ExecutionPolicy Bypass -File src\crawler\crawl_batches.ps1                         # VietnamWorks, lô 100, tới 07:30
  powershell -ExecutionPolicy Bypass -File src\crawler\crawl_batches.ps1 -Until 23:00 -BatchSize 50
  powershell -ExecutionPolicy Bypass -File src\crawler\crawl_batches.ps1 -Sources itviec,vietnamworks -MaxBatches 3
Chạy nền, tắt cửa sổ vẫn chạy:
  Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','src\crawler\crawl_batches.ps1'

Dừng khi: tới giờ -Until (qua nửa đêm thì là giờ đó ngày mai), đủ -MaxBatches, hết job mới, hoặc trang chặn bot.
Lô lỗi (DB / mạng) -> nghỉ 1 phút rồi chạy lô sau. Log: logs\crawl_batches_<ngày>.log (ghi khi xong mỗi lô).
Giữ máy không tự ngủ trong lúc chạy (không đổi cài đặt; gập nắp / bấm Sleep thì vẫn ngủ).
Đo 2026-10-15 (RTX 3050 4 GB, bge-m3 CPU): ~26 phút / lô 100 job, ~7% là tin đăng lại bị bỏ.
#>
param(
    [string[]]$Sources = @("vietnamworks"),
    [int]$BatchSize = 100,
    [string]$Until = "07:30",
    [int]$MaxBatches = 0
)
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$log = Join-Path $repo ("logs\crawl_batches_" + (Get-Date -Format "yyyyMMdd") + ".log")
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$stopAt = (Get-Date).Date.Add([TimeSpan]::Parse($Until))
if ($stopAt -le (Get-Date)) { $stopAt = $stopAt.AddDays(1) }
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8  # đọc đúng tiếng Việt python in ra
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
function Log($m) { $m | Out-File $log -Append -Encoding utf8 }

Set-Location (Join-Path $repo "src")
Log "=== bắt đầu $(Get-Date -Format 'yyyy-MM-dd HH:mm'): nguồn $($Sources -join ', '), lô $BatchSize, dừng lúc $($stopAt.ToString('yyyy-MM-dd HH:mm'))"
for ($i = 1; (Get-Date) -lt $stopAt -and ($MaxBatches -le 0 -or $i -le $MaxBatches); $i++) {
    Log "=== lô $i bắt đầu $(Get-Date -Format 'HH:mm:ss')"
    $out = & python -u -m crawler.run @Sources --limit $BatchSize --ingest 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    $out | Where-Object { $_ -notmatch 'DEBUG|Loading weights|RemoteException' } | ForEach-Object { Log $_ }
    Log "=== lô $i xong $(Get-Date -Format 'HH:mm:ss'), exit $code"
    $text = $out -join "`n"
    if ($text -match 'DỪNG') { Log "=== dừng: trang chặn bot"; break }
    if ($code -eq 0 -and -not ($text -match '\] \+[1-9]')) { Log "=== dừng: hết job mới"; break }
    if ($code -ne 0) { Start-Sleep 60 }
}
Log "=== KẾT THÚC $(Get-Date -Format 'HH:mm:ss')"
