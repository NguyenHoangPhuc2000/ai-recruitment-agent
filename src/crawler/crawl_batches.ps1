<#
crawl_batches.ps1 — crawl job theo lô rồi nạp DB (Postgres + Qdrant + trích kỹ năng), chạy lâu không cần trông.

CHẠY (PowerShell, từ thư mục gốc repo; Postgres, Qdrant, Ollama phải đang chạy):
  powershell -ExecutionPolicy Bypass -File src\crawler\crawl_batches.ps1                         # VietnamWorks, lô 100, tới 07:30
  powershell -ExecutionPolicy Bypass -File src\crawler\crawl_batches.ps1 -Until 23:00 -BatchSize 50
  powershell -ExecutionPolicy Bypass -File src\crawler\crawl_batches.ps1 -Sources itviec,vietnamworks -MaxBatches 3
  ... -Device cpu    # nhúng trên CPU (mặc định cuda; web app đang chạy cùng lúc thì nên dùng cpu)
  ... -OllamaUrl http://localhost:11434/api/generate   # LLM trích kỹ năng (mặc định Ollama trong Docker, cổng 11435)
Chạy nền, tắt cửa sổ vẫn chạy:
  Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File','src\crawler\crawl_batches.ps1'

Dừng khi: tới giờ -Until (qua nửa đêm thì là giờ đó ngày mai), đủ -MaxBatches, hết job mới, hoặc trang chặn bot.
Lô lỗi (DB / mạng) -> nghỉ 1 phút rồi chạy lô sau. Mỗi dòng tiến độ in ra màn hình kèm giờ và ghi ngay vào
logs\crawl_batches_<ngày>.log; chạy nền thì xem trực tiếp: Get-Content logs\crawl_batches_<ngày>.log -Wait -Tail 20
Giữ máy không tự ngủ trong lúc chạy (không đổi cài đặt; gập nắp / bấm Sleep thì vẫn ngủ).
Đo (RTX 3050 4 GB): bge-m3 CPU ~26 phút / lô 100 job (2026-10-15). GPU (mặc định, 2026-10-16): nhúng hết lô rồi mới
trích kỹ năng (~2,3 s/job) -> ước ~14 phút / lô 100. Ollama trên Windows nên tắt (giữ ~2,5 GB VRAM); script dùng
Ollama trong Docker. ~7% là tin đăng lại bị bỏ.
#>
param(
    [string[]]$Sources = @("vietnamworks"),
    [int]$BatchSize = 100,
    [string]$Until = "12:30",
    [int]$MaxBatches = 0,
    [string]$Device = "cuda",
    [string]$OllamaUrl = "http://localhost:11435/api/generate"
)
$repo = Resolve-Path (Join-Path $PSScriptRoot "..\..")
$log = Join-Path $repo ("logs\crawl_batches_" + (Get-Date -Format "yyyyMMdd") + ".log")
New-Item -ItemType Directory -Force (Split-Path $log) | Out-Null
$stopAt = (Get-Date).Date.Add([TimeSpan]::Parse($Until))
if ($stopAt -le (Get-Date)) { $stopAt = $stopAt.AddDays(1) }
$env:PYTHONIOENCODING = "utf-8"
# Crawl chạy riêng (không có lượt CV của web app) -> nhúng bge-m3 trên GPU; ghi đè EMBEDDING_DEVICE=cpu trong .env
$env:EMBEDDING_DEVICE = $Device
$env:OLLAMA_URL = $OllamaUrl  # Ollama trên Windows tắt để nhường VRAM -> dùng Ollama trong Docker
[Console]::OutputEncoding = [Text.Encoding]::UTF8  # đọc đúng tiếng Việt python in ra
Add-Type -Namespace W -Name P -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
[W.P]::SetThreadExecutionState([uint32]"0x80000001") | Out-Null  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
function Log($m) { $m = "$(Get-Date -Format 'HH:mm:ss') $m"; Write-Host $m; $m | Out-File $log -Append -Encoding utf8 }

Set-Location (Join-Path $repo "src")
Log "=== bắt đầu $(Get-Date -Format 'yyyy-MM-dd HH:mm'): nguồn $($Sources -join ', '), lô $BatchSize, nhúng trên $Device, LLM $OllamaUrl, dừng lúc $($stopAt.ToString('yyyy-MM-dd HH:mm'))"
for ($i = 1; (Get-Date) -lt $stopAt -and ($MaxBatches -le 0 -or $i -le $MaxBatches); $i++) {
    Log "=== lô $i bắt đầu"
    $buf = New-Object Text.StringBuilder
    # in + ghi log từng dòng ngay khi python in ra (thấy được đang chạy tới đâu)
    & python -u -m crawler.run @Sources --limit $BatchSize --ingest 2>&1 | ForEach-Object {
        $line = "$_"
        [void]$buf.AppendLine($line)
        if ($line -notmatch 'DEBUG|Loading weights|RemoteException' -and $line.Trim()) { Log $line }
    }
    $code = $LASTEXITCODE
    Log "=== lô $i xong, exit $code"
    $text = $buf.ToString()
    if ($text -match 'DỪNG') { Log "=== dừng: trang chặn bot"; break }
    if ($code -eq 0 -and -not ($text -match '\] \+[1-9]')) { Log "=== dừng: hết job mới"; break }
    if ($code -ne 0) { Start-Sleep 60 }
}
Log "=== KẾT THÚC"
