<#
ninfer-easy (Windows) - NInfer + Qwen 4 35B-A3B on one NVIDIA card, without the fiddly parts.

  .\ninfer-easy.ps1 check                    is this PC ready?
  .\ninfer-easy.ps1 run                      looks at your card, picks the best Qwen 4 35B-A3B that fits, starts it
  .\ninfer-easy.ps1 models                   which model and context fit this card (nothing is downloaded)
  .\ninfer-easy.ps1 convert my-qwen4.gguf    your own Qwen 4 35B-A3B GGUF (fine-tune, uncensored...) -> NInfer
  .\ninfer-easy.ps1 run -Model models\X.ninfer -Table models\X-ngram-table.ninfer

Options:  -Dir DIR (default .\ninfer)  -Port N (8080)  -Ctx N (default: the most that fits)  -Gpu N  -Release TAG (default: latest)
          -Quant q8_0|q4_k_m|iq4_xs|iq3_s|iq3_xxs-uncensored|iq2_s|iq1_s (skip the question)  -Vram GB (plan for this much free VRAM)  -Yes
          -Id NAME (model name for apps, default qwen4-35b-a3b)  -TableFormat iq4_nl|q8_0|bf16 (run: n-gram table, iq4_nl 11.5 GB by default)
          -Vision  -Mmproj FILE (convert)  -NoBrowser   run ... -- <extra ninfer-serve options>

If Windows blocks the script:  powershell -ExecutionPolicy Bypass -File .\ninfer-easy.ps1 run
NInfer is https://github.com/iamwavecut/ninfer-all (Apache-2.0). This helper only downloads it and calls it.
#>
param(
  [Parameter(Position = 0)][string]$Command = "help",
  [Parameter(Position = 1)][string]$Gguf = "",
  [string]$Dir = ".\ninfer",
  [int]$Port = 8080,
  [int]$Ctx = 0,
  [string]$Gpu = "",
  [string]$Release = "",
  [string]$Model = "",
  [string]$Table = "",
  [string]$Mmproj = "",
  [string]$Id = "qwen4-35b-a3b",
  [ValidateSet("iq4_nl", "q8_0", "bf16")][string]$TableFormat = "iq4_nl",
  [double]$Vram = 0,
  [string]$Quant = "",
  [switch]$Yes,
  [switch]$Vision,
  [switch]$NoBrowser,
  [Parameter(ValueFromRemainingArguments = $true)][string[]]$Extra
)
$ErrorActionPreference = "Continue"   # native tools report through exit codes; PS 5.1 turns their stderr into errors under "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$GH = "iamwavecut/ninfer-all"
$HF = "https://huggingface.co"
$MODEL_REPO = "WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3"
$MODEL_FILE = "Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer"
$TABLE_REPO = "WaveCut/Qwen4-35B-A3B-ngram-table-NInfer-v3"
# n-gram tables by the author: BF16 41 GB (his recommendation), Q8_0 21.8 GB, IQ4_NL 11.5 GB (default here: smallest download)
$BASE_REPO = "Qwen/Qwen4-35B-A3B"
# Ready NInfer files of Qwen 4 35B-A3B by WaveCut, best quality first. Bytes = file size on Hugging Face.
$MODELS = @(
  [pscustomobject]@{ Key = "q8_0";               Repo = "WaveCut/Qwen4-35B-A3B-Q8_0-NInfer-v3";                       File = "Qwen4-35B-A3B-Q8_0-ninfer-v3.ninfer";                       Bytes = 39374825216; Note = "best quality (48 GB cards)" },
  [pscustomobject]@{ Key = "q4_k_m";             Repo = "WaveCut/Qwen4-35B-A3B-UD-Q4_K_M-NInfer-v3";                  File = "Qwen4-35B-A3B-UD-Q4_K_M-ninfer-v3.ninfer";                  Bytes = 24811153152; Note = "very good (32 GB cards)" },
  [pscustomobject]@{ Key = "iq4_xs";             Repo = "WaveCut/Qwen4-35B-A3B-UD-IQ4_XS-NInfer-v3";                  File = "Qwen4-35B-A3B-UD-IQ4_XS-ninfer-v3.ninfer";                  Bytes = 21638727424; Note = "good, the one in our video (24 GB cards)" },
  [pscustomobject]@{ Key = "iq3_s";              Repo = "WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-NInfer-v3";              File = "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-ninfer-v3.ninfer";              Bytes = 18232594688; Note = "a bit weaker, more room for context" },
  [pscustomobject]@{ Key = "iq3_xxs-uncensored"; Repo = "WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-NInfer-v3"; File = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-Uncensored-ninfer-v3.ninfer"; Bytes = 17282912512; Note = "uncensored version"; Extra = $true },
  [pscustomobject]@{ Key = "iq2_s";              Repo = "WaveCut/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-NInfer-v3";              File = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-ninfer-v3.ninfer";              Bytes = 14969385216; Note = "noticeably weaker" },
  [pscustomobject]@{ Key = "iq1_s";              Repo = "WaveCut/Qwen4-35B-A3B-UD-IQ1_S-NInfer-v3";                   File = "Qwen4-35B-A3B-UD-IQ1_S-ninfer-v3.ninfer";                   Bytes = 10850150144; Note = "weakest, for 16 GB cards" }
)
# Memory on the card, measured with IQ4_XS on an RTX 4090 (Windows, 2026-12-08): the file + about 470 MiB
# for buffers + 23.5 MiB per 1,024 tokens of context (BF16 KV cache); we keep 200 MiB spare.
$BASE_MIB = 470; $KV_MIB_PER_1K = 23.5; $SPARE_MIB = 200
$MIN_CTX = 4096; $GOOD_CTX = 16384; $MAX_CTX = 131072

function Say($m)  { Write-Host ">> $m" -ForegroundColor Magenta }
function Ok($m)   { Write-Host "OK $m" -ForegroundColor Green }
function Warn($m) { Write-Host "!  $m" -ForegroundColor Yellow }
function Die($m)  { Write-Host "X  $m" -ForegroundColor Red; exit 1 }
function Gb($b)   { "{0:N1} GB" -f ($b / 1e9) }
function FreeBytes($path) { (New-Object System.IO.DriveInfo ([System.IO.Path]::GetPathRoot((Resolve-Path $path).Path))).AvailableFreeSpace }

if ($Extra -and $Extra[0] -eq "--") { $Extra = $Extra[1..($Extra.Count - 1)] }
New-Item -ItemType Directory -Force -Path $Dir | Out-Null
$Dir = (Resolve-Path $Dir).Path
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"   # CUDA numbers the cards the way nvidia-smi does

# ---------------------------------------------------------------- check
function Pick-Gpu {
  $rows = & nvidia-smi --query-gpu=index,memory.free,compute_cap,name --format=csv,noheader,nounits
  $gpus = @($rows | ForEach-Object { $c = $_ -split ",\s*"; [pscustomobject]@{ Index = $c[0]; Free = [int]$c[1]; CC = $c[2]; Name = $c[3] } })
  if ($script:Gpu -eq "") { $script:Gpu = ($gpus | Sort-Object Free -Descending | Select-Object -First 1).Index }
  $g = $gpus | Where-Object { $_.Index -eq $script:Gpu }
  if (-not $g) { Die "there is no GPU number $script:Gpu (nvidia-smi lists: $($gpus.Index -join ' '))" }
  $script:GpuInfo = $g
}

function Check([switch]$Strict) {
  if (-not [Environment]::Is64BitOperatingSystem) { Die "NInfer needs 64-bit Windows" }
  if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { Die "no NVIDIA driver found (nvidia-smi is missing) - install the NVIDIA driver first" }
  $cuda = [regex]::Match((& nvidia-smi | Out-String), "CUDA (?:UMD )?Version:\s*([0-9.]+)").Groups[1].Value
  if (-not $cuda) { Die "nvidia-smi does not answer - is the NVIDIA driver working?" }
  if ([int]($cuda.Split(".")[0]) -lt 12) { Die "the driver supports CUDA $cuda; NInfer needs a driver for CUDA 12 or newer - update the NVIDIA driver" }
  $drv = (& nvidia-smi --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1)
  Ok "NVIDIA driver $drv (CUDA $cuda)"
  Pick-Gpu
  Ok "GPU $($GpuInfo.Index): $($GpuInfo.Name), compute $($GpuInfo.CC), $($GpuInfo.Free) MiB free"
  if ($GpuInfo.CC -and [int]($GpuInfo.CC.Split(".")[0]) -lt 7) { Die "this card is older than Volta (compute $($GpuInfo.CC)); NInfer needs compute 7.0 or newer" }
  $small = Need-MiB ($MODELS[-1].Bytes) $MIN_CTX
  if ((Budget-MiB) -lt $small) {
    $m = "the smallest Qwen 4 35B-A3B needs about $([math]::Round($small / 1024, 1)) GB of free VRAM; GPU $($GpuInfo.Index) has $([math]::Round((Budget-MiB) / 1024, 1)) GB free"
    if ($Strict) { Die "$m - close other GPU programs (games, browsers with video) or pick a card with -Gpu N" } else { Warn $m }
  }
  $vc = (Test-Path "$env:WINDIR\System32\vcruntime140_1.dll") -and (Test-Path "$env:WINDIR\System32\msvcp140.dll")
  if ($vc) { Ok "Microsoft Visual C++ runtime is installed" }
  else {
    $m = "the Microsoft Visual C++ 2015-2022 runtime is missing. Install it: winget install Microsoft.VCRedist.2015+.x64  (or https://aka.ms/vs/17/release/vc_redist.x64.exe)"
    if ($Strict) { Die $m } else { Warn $m }
  }
  Ok "free disk for $Dir : $(Gb (FreeBytes $Dir)) (model 11-39 GB depending on the card + n-gram table 11.5 GB)"
}

# ---------------------------------------------------------------- which model fits
function Budget-MiB { if ($Vram -gt 0) { return [double]$Vram * 1024 } else { return [double]$GpuInfo.Free } }
function Need-MiB([double]$bytes, [int]$ctx) { return $bytes / 1MB + $BASE_MIB + $SPARE_MIB + $KV_MIB_PER_1K * $ctx / 1024 }
function Fit-Ctx([double]$bytes) {
  $left = (Budget-MiB) - $bytes / 1MB - $BASE_MIB - $SPARE_MIB
  $c = [int]([math]::Floor($left / $KV_MIB_PER_1K) * 1024)
  if ($c -gt $MAX_CTX) { $c = $MAX_CTX }
  return $c
}
function Ctx-Text([int]$c) { if ($c -lt $MIN_CTX) { return "does not fit" } else { return "fits, context up to $([math]::Floor($c / 1024))K" } }

function Show-Models {
  $b = Budget-MiB
  if ($Vram -gt 0) { Say "planning for $Vram GB of free VRAM (-Vram)" } else { Say "GPU $($GpuInfo.Index) $($GpuInfo.Name): $([math]::Round($b / 1024, 1)) GB of VRAM free right now" }
  $script:Rec = $null
  for ($i = 0; $i -lt $MODELS.Count; $i++) {
    $m = $MODELS[$i]; $c = Fit-Ctx $m.Bytes
    if ($null -eq $Rec -and -not $m.Extra -and $c -ge $GOOD_CTX) { $script:Rec = $i }
  }
  if ($null -eq $Rec) { for ($i = $MODELS.Count - 1; $i -ge 0; $i--) { if ((Fit-Ctx $MODELS[$i].Bytes) -ge $MIN_CTX) { $script:Rec = $i; break } } }
  Write-Host ""
  for ($i = 0; $i -lt $MODELS.Count; $i++) {
    $m = $MODELS[$i]; $c = Fit-Ctx $m.Bytes
    $mark = "  "; if ($i -eq $Rec) { $mark = "->" }
    $line = "{0} {1}  {2,-19} {3,5:N1} GB  {4,-27} {5}" -f $mark, ($i + 1), $m.Key, ($m.Bytes / 1e9), (Ctx-Text $c), $m.Note
    if ($c -lt $MIN_CTX) { Write-Host $line -ForegroundColor DarkGray } elseif ($i -eq $Rec) { Write-Host $line -ForegroundColor Green } else { Write-Host $line }
  }
  Write-Host ""
  Write-Host "   Bigger file = smarter model. Context = how much text it keeps in mind at once (1K is about 750 words)."
  Write-Host "   Free VRAM depends on what else runs: close games and video in browsers to fit a bigger model."
  Write-Host ""
}

function Choose-Model {
  Show-Models
  if ($Quant) {
    $i = -1; for ($k = 0; $k -lt $MODELS.Count; $k++) { if ($MODELS[$k].Key -eq $Quant.ToLower()) { $i = $k } }
    if ($i -lt 0) { Die "-Quant $Quant is not one of: $(($MODELS | ForEach-Object { $_.Key }) -join ', ')" }
  } elseif ($null -eq $Rec) {
    Die "no Qwen 4 35B-A3B fits in $([math]::Round((Budget-MiB) / 1024, 1)) GB of free VRAM - close other GPU programs, or use a bigger card"
  } elseif ($Yes -or [Console]::IsInputRedirected) {
    $i = $Rec
  } else {
    $ans = Read-Host "Which one? Enter = $($Rec + 1) ($($MODELS[$Rec].Key))"
    if ($ans -eq "") { $i = $Rec } elseif ($ans -match '^\d+$' -and [int]$ans -ge 1 -and [int]$ans -le $MODELS.Count) { $i = [int]$ans - 1 } else { Die "type a number from 1 to $($MODELS.Count)" }
  }
  $script:Pick = $MODELS[$i]
  $fit = Fit-Ctx $Pick.Bytes
  if ($Ctx -le 0) {
    if ($fit -lt $MIN_CTX) { Die "$($Pick.Key) does not fit in $([math]::Round((Budget-MiB) / 1024, 1)) GB of free VRAM - pick a smaller one" }
    $script:Ctx = $fit
  } elseif ($Ctx -gt $fit) { Warn "-Ctx $Ctx is more than fits ($fit) - the server may refuse to start" }
  Ok "model $($Pick.Key), context $Ctx tokens"
}

# ---------------------------------------------------------------- downloads
function Fetch($url, $out) {
  if ((Test-Path $out) -and (Get-Item $out).Length -gt 0) { Ok "$(Split-Path $out -Leaf) is already here"; return }
  & curl.exe -fL --retry 5 --retry-delay 5 -C - -# -o "$out.part" $url
  if ($LASTEXITCODE -ne 0) { Die "download failed: $url (run again to resume)" }
  Move-Item -Force "$out.part" $out
}

function Hf-Fetch($repo, $file, $out) {
  $url = "$HF/$repo/resolve/main/$file"
  $want = $null
  $head = & curl.exe -fsSI -m 30 $url 2>$null
  foreach ($l in $head) { if ($l -match "^x-linked-size:\s*(\d+)") { $want = [int64]$Matches[1] } }
  if ((Test-Path $out) -and (Get-Item $out).Length -gt 0) {
    $have = (Get-Item $out).Length
    if (-not $want -or $want -eq $have) { Ok "$file is already here"; return }
    Warn "$file is $have bytes, Hugging Face says $want - resuming"; Move-Item -Force $out "$out.part"
  }
  if ($want) {
    $avail = FreeBytes (Split-Path $out)
    if ($avail -le $want) { Die "not enough disk for $file : needs $(Gb $want), $(Gb $avail) free" }
    Say "$file ($(Gb $want))"
  }
  Fetch $url $out
}

# ---------------------------------------------------------------- release
function Resolve-Release {
  $api = "https://api.github.com/repos/$GH/releases/latest"
  if ($Release) { $api = "https://api.github.com/repos/$GH/releases/tags/$Release" }
  try { $r = Invoke-RestMethod -ErrorAction Stop -Uri $api -Headers @{ Accept = "application/vnd.github+json"; "User-Agent" = "ninfer-easy" } -TimeoutSec 30 }
  catch { Die "cannot read the NInfer release list from GitHub ($api)" }
  $script:Tag = $r.tag_name
  $want = "^ninfer-windows-x64-cuda12\.9-sm70-75-80-86-89-[0-9a-f]{12}\.7z\.\d{3}$"
  if ($GpuInfo -and $GpuInfo.CC -and [int]($GpuInfo.CC.Split(".")[0]) -ge 12) { $want = "^ninfer-windows-x64-cuda13\.4-sm75-80-86-89-120a-[0-9a-f]{12}\.7z\.\d{3}$" }
  $script:Vols = @($r.assets | Where-Object { $_.name -match $want } | Sort-Object name)
  if ($Vols.Count -eq 0) { Die "release $Tag has no Windows build that matches this card" }
  $script:RelName = $Vols[0].name -replace "\.7z\.\d{3}$", ""
  $script:Sums = $r.assets | Where-Object { $_.name -eq "SHA256SUMS-$RelName.txt" } | Select-Object -First 1
}

function Find-7z {
  $c = Get-Command 7z -ErrorAction SilentlyContinue
  if ($c) { return $c.Source }
  foreach ($p in @("$env:ProgramFiles\7-Zip\7z.exe", "${env:ProgramFiles(x86)}\7-Zip\7z.exe")) { if (Test-Path $p) { return $p } }
  return $null
}

function Get-Release {
  Resolve-Release
  $script:RelDir = Join-Path $Dir $RelName
  if (Test-Path (Join-Path $RelDir "ninfer-serve.exe")) { Ok "NInfer $Tag is already unpacked"; return }
  Say "NInfer $Tag : downloading $RelName"
  $dl = Join-Path $Dir "downloads"; New-Item -ItemType Directory -Force -Path $dl | Out-Null
  foreach ($a in $Vols) { Fetch $a.browser_download_url (Join-Path $dl $a.name) }
  if ($Sums) {
    $sf = Join-Path $dl $Sums.name; Fetch $Sums.browser_download_url $sf
    foreach ($line in Get-Content $sf) {
      if ($line -match "^([0-9a-fA-F]{64})\s+\*?(.+)$") {
        $f = Join-Path $dl $Matches[2].Trim()
        if ((Get-FileHash -Algorithm SHA256 $f).Hash -ne $Matches[1].ToUpper()) { Die "checksum mismatch for $f - delete $dl and run again" }
      }
    }
    Ok "checksums match"
  } else { Warn "this release has no SHA256SUMS file for $RelName - not verified" }
  Say "unpacking"
  $first = Join-Path $dl $Vols[0].name
  $sevenZip = Find-7z
  if (-not $sevenZip -and (Get-Command winget -ErrorAction SilentlyContinue)) {
    Say "7-Zip is needed to unpack NInfer - installing it with winget"
    & winget install --id 7zip.7zip -e --accept-source-agreements --accept-package-agreements
    $sevenZip = Find-7z
  }
  if ($sevenZip) { & $sevenZip x -y "-o$Dir" $first | Out-Null; if ($LASTEXITCODE -ne 0) { Die "7-Zip could not unpack $first" } }
  else {
    & tar.exe -xf $first -C $Dir
    if ($LASTEXITCODE -ne 0) { Die "install 7-Zip (https://www.7-zip.org) and run again" }
  }
  if (-not (Test-Path (Join-Path $RelDir "ninfer-serve.exe"))) { Die "unpacked, but $RelDir\ninfer-serve.exe is missing" }
  Ok "NInfer $Tag ready: $RelDir"
}

# ---------------------------------------------------------------- run
function Q($s) { if ($s -match '[\s"]') { '"' + ($s -replace '"', '\"') + '"' } else { $s } }

function Run {
  Check -Strict
  $md = Join-Path $Dir "models"; New-Item -ItemType Directory -Force -Path $md | Out-Null
  if ($Model) {
    if (-not (Test-Path $Model)) { Die "no such model file: $Model" }
    $script:Model = (Resolve-Path $Model).Path
    if ($Table) { if (-not (Test-Path $Table)) { Die "no such table file: $Table" }; $script:Table = (Resolve-Path $Table).Path }
    if ($Ctx -le 0) {
      $script:Ctx = Fit-Ctx (Get-Item $Model).Length
      if ($Ctx -lt $MIN_CTX) { Die "$(Split-Path $Model -Leaf) does not fit in $([math]::Round((Budget-MiB) / 1024, 1)) GB of free VRAM" }
      Ok "context $Ctx tokens (the most that fits next to this model)"
    }
    Get-Release
  } else {
    Choose-Model
    Get-Release
    $TABLE_FILE = "Qwen4-35B-A3B-ngram-table-$($TableFormat.ToUpper())-ninfer-v3.ninfer"
    Say "Qwen 4 35B-A3B $($Pick.Key) (ready NInfer files by WaveCut, n-gram table $($TableFormat.ToUpper()))"
    Hf-Fetch $Pick.Repo $Pick.File (Join-Path $md $Pick.File)
    Hf-Fetch $TABLE_REPO $TABLE_FILE (Join-Path $md $TABLE_FILE)
    $script:Model = Join-Path $md $Pick.File; $script:Table = Join-Path $md $TABLE_FILE
  }
  $a = @((Q $Model), "--model-id", $Id, "--max-context", $Ctx, "--port", $Port)
  if ($Table) { $a += @("--ngram-table", (Q $Table)) }
  if ($Vision) { $a += "--vision" }
  if ($Extra) { $a += ($Extra | ForEach-Object { Q $_ }) }
  try { Invoke-WebRequest -ErrorAction Stop -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$Port/v1/models" | Out-Null; $busy = $true } catch { $busy = $false }
  if ($busy) { Die "something already answers on port $Port - stop it or use -Port N" }
  $log = Join-Path $Dir "ninfer-serve.log"; $err = Join-Path $Dir "ninfer-serve.err.log"
  Say "starting the server on GPU $($GpuInfo.Index) (log: $log)"
  $env:CUDA_VISIBLE_DEVICES = $GpuInfo.Index
  $p = Start-Process -FilePath (Join-Path $RelDir "ninfer-serve.exe") -ArgumentList ($a -join " ") -WorkingDirectory $RelDir `
       -RedirectStandardOutput $log -RedirectStandardError $err -NoNewWindow -PassThru
  try {
    $t = 0
    while ($true) {
      if ($p.HasExited) { Get-Content $err, $log -Tail 25 -ErrorAction SilentlyContinue; Die "the server stopped while loading - the log lines above say why" }
      try { Invoke-WebRequest -ErrorAction Stop -UseBasicParsing -TimeoutSec 2 "http://127.0.0.1:$Port/v1/models" | Out-Null; break } catch {}
      Start-Sleep 1; $t++; if ($t % 15 -eq 0) { Say "loading the model... $t s" }
    }
    Ok "ready in $t s"
    Write-Host ""
    # not every NInfer build carries the chat page (the Windows builds of 2026-12-08 do not)
    try { Invoke-WebRequest -ErrorAction Stop -UseBasicParsing -TimeoutSec 3 "http://127.0.0.1:$Port/" | Out-Null; $webui = $true } catch { $webui = $false }
    if ($webui) { Write-Host "   Chat in your browser:  http://localhost:$Port" }
    else { Write-Host "   This NInfer build has no chat page. Chat with any OpenAI-compatible app pointed at the API below." }
    Write-Host "   API for your apps:     http://localhost:$Port/v1   (OpenAI- and Anthropic-compatible, model `"$Id`", no API key)"
    Write-Host "   Stop: Ctrl+C"
    Write-Host ""
    if ($webui -and -not $NoBrowser) { Start-Process "http://localhost:$Port" }
    $seen = 0
    while (-not $p.HasExited) {
      Start-Sleep 1
      $lines = @(Get-Content $err -ErrorAction SilentlyContinue)
      if ($lines.Count -gt $seen) { $lines[$seen..($lines.Count - 1)] | ForEach-Object { Write-Host $_ }; $seen = $lines.Count }
    }
  } finally {
    # ninfer-serve starts a worker process: stop the whole tree
    if (-not $p.HasExited) { & taskkill.exe /PID $p.Id /T /F | Out-Null; Say "server stopped" }
  }
}

# ---------------------------------------------------------------- convert
$GGUF_INFO = @'
import struct, sys
f = open(sys.argv[1], "rb")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def rs(): return f.read(rd("Q")).decode("utf-8", "replace")
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
         35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3"}
# block types NInfer's converter reads (tools/convert/sources/gguf.py, release 2026-12-08.1)
READS = {0, 1, 2, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26, 27, 29, 30, 39, 40, 42, 142, 143}
def skip(t):
    if t in SZ: f.seek(SZ[t], 1)
    elif t == 8: f.seek(rd("Q"), 1)
    elif t == 9:
        it, n = rd("I"), rd("Q")
        if it in SZ: f.seek(SZ[it] * n, 1)
        else:
            for _ in range(n): skip(it)
    else: raise SystemExit("bad GGUF value type %d" % t)
if f.read(4) != b"GGUF": raise SystemExit("not a GGUF file")
rd("I"); nt, nkv = rd("Q"), rd("Q")
arch = "?"
for _ in range(nkv):
    k, t = rs(), rd("I")
    if k == "general.architecture" and t == 8: arch = rs()
    else: skip(t)
mtp = table = 0; ttype = "-"; bad = set()
for _ in range(nt):
    name = rs(); nd = rd("I"); f.seek(8 * nd, 1); ty = rd("I"); f.seek(8, 1)
    if name.startswith("blk.40."): mtp = 1
    if name == "per_layer_token_embd.weight": table = 1; ttype = NAMES.get(ty, str(ty))
    if ty not in READS: bad.add(NAMES.get(ty, "type%d" % ty))
print(arch or "?", mtp, table, ttype, ",".join(sorted(bad)) or "-")
'@

function Find-Python {
  $cands = @()
  if (Get-Command py -ErrorAction SilentlyContinue) { $cands += @(@("py", "-3.13"), @("py", "-3.12"), @("py", "-3.11")) }
  if (Get-Command python -ErrorAction SilentlyContinue) { $cands += , @("python") }
  foreach ($c in $cands) {
    $exe = $c[0]; $pre = @(); if ($c.Count -gt 1) { $pre = $c[1..($c.Count - 1)] }
    try { & $exe @pre -c "import sys; sys.exit(sys.version_info < (3, 11))" *> $null; if ($LASTEXITCODE -eq 0) { return , $c } } catch {}
  }
  return $null
}

function Gguf-Info($py, $file) {
  $tmp = Join-Path $env:TEMP "ninfer-easy-gguf.py"; Set-Content -Path $tmp -Value $GGUF_INFO -Encoding ASCII
  $exe = $py[0]; $pre = @(); if ($py.Count -gt 1) { $pre = $py[1..($py.Count - 1)] }
  $o = & $exe @pre $tmp $file
  if ($LASTEXITCODE -ne 0) { Die "could not read $file as a GGUF" }
  return ($o -split "\s+")
}

function Convert-Model {
  if (-not $Gguf) { Die "which GGUF? usage: .\ninfer-easy.ps1 convert my-qwen4.gguf" }
  if (-not (Test-Path $Gguf)) { Die "no such file: $Gguf" }
  $g = (Resolve-Path $Gguf).Path
  if (-not (Get-Command git -ErrorAction SilentlyContinue)) { Die "git is missing - install it: winget install Git.Git (then open a new PowerShell)" }
  $py0 = Find-Python
  if (-not $py0) { Die "the converter needs Python 3.11 or newer - install it: winget install Python.Python.3.12 (then open a new PowerShell)" }
  $info = Gguf-Info $py0 $g
  if ($info[0] -ne "qwen4exp") { Die "this helper converts Qwen 4 35B-A3B GGUFs (architecture qwen4exp); yours is '$($info[0])'. Other families: https://github.com/$GH/blob/master/docs/weight-conversion.md" }
  if ($info[4] -ne "-") { Die "this GGUF has tensors in $($info[4]), which NInfer's converter cannot read. Take another quant of the same model: a K-quant (Q4_K_M, Q5_K_M, Q6_K), Q8_0 or an IQ quant (IQ4_XS, IQ3_M, IQ2_M...). Note: bartowski's Q5_K_M keeps its n-gram table in Q5_1 - his IQ4_XS or any Unsloth quant works" }
  $tsrc = $g; $ttype = $info[3]
  if ($info[2] -ne "1") {
    $sib = $g -replace "-00001-of-00002\.gguf$", "-00002-of-00002.gguf"
    $sinfo = $null; if (($sib -ne $g) -and (Test-Path $sib)) { $sinfo = Gguf-Info $py0 $sib }
    if ($sinfo -and $sinfo[2] -eq "1") {
      if ($sinfo[4] -ne "-") { Die "the second part has tensors NInfer's converter cannot read: $($sinfo[4])" }
      $tsrc = $sib; $ttype = $sinfo[3]
    } else { Die "the n-gram table is not in this file - put the second part (...-00002-of-00002.gguf) next to it" }
  }
  if (@("IQ4_NL", "Q8_0", "BF16") -notcontains $ttype) { Die "the n-gram table is stored as $ttype; NInfer reads tables in BF16, Q8_0 or IQ4_NL. Take another quant of the model (e.g. IQ4_XS or an Unsloth one)" }
  $comps = "text"; if ($info[1] -eq "1") { $comps = "text,mtp" }
  $srcs = @("--source", "gguf=$g", "--source", "ngram=$tsrc")
  if ($Mmproj) { if (-not (Test-Path $Mmproj)) { Die "no such mmproj: $Mmproj" }; $comps += ",vision"; $srcs += @("--source", "vision=$((Resolve-Path $Mmproj).Path)") }
  Ok "Qwen 4 35B-A3B GGUF: parts $comps, n-gram table $ttype in $(Split-Path $tsrc -Leaf), all block types readable"

  $name = [IO.Path]::GetFileNameWithoutExtension($g) -replace "-00001-of-00002$", ""
  $name = ($name.ToLower() -replace "[^a-z0-9._-]", "-")
  $md = Join-Path $Dir "models"; New-Item -ItemType Directory -Force -Path $md | Out-Null
  $out = Join-Path $md "$name-ninfer-v3.ninfer"; $tout = Join-Path $md "$name-ngram-table-ninfer-v3.ninfer"
  $needB = (Get-Item $g).Length + 2e9
  if ((FreeBytes $Dir) -le $needB) { Die "not enough disk in $Dir : needs about $(Gb $needB)" }

  Resolve-Release
  $envDir = Join-Path $Dir "convert-env"; $py = Join-Path $envDir "Scripts\python.exe"
  $src = Join-Path $Dir "ninfer-src-$Tag"; $base = Join-Path $Dir "base\Qwen4-35B-A3B"
  $ready = $false
  if (Test-Path $py) { & $py -c "import torch, numpy, gguf, huggingface_hub" *> $null; $ready = ($LASTEXITCODE -eq 0) }
  if (-not $ready) {
    Say "Python packages for the converter (CPU PyTorch, about 1 GB, once)"
    $exe = $py0[0]; $pre = @(); if ($py0.Count -gt 1) { $pre = $py0[1..($py0.Count - 1)] }
    & $exe @pre -m venv $envDir
    & $py -m pip install -q --upgrade pip
    & $py -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    & $py -m pip install -q numpy gguf safetensors huggingface_hub
    if ($LASTEXITCODE -ne 0) { Die "pip could not install the packages" }
  }
  Ok "converter packages: torch $(& $py -c 'import torch; print(torch.__version__)')"
  if (-not (Test-Path (Join-Path $src "tools\convert"))) {
    Say "NInfer converter source, release $Tag (only its tools\ folder)"
    if (Test-Path $src) { Remove-Item -Recurse -Force $src }
    $gl = Join-Path $Dir "git.log"
    & git -c advice.detachedHead=false clone -q --depth 1 --filter=blob:none --sparse --branch $Tag "https://github.com/$GH.git" $src *> $gl
    if ($LASTEXITCODE -ne 0) { Get-Content $gl; Die "could not get the converter source" }
    & git -C $src sparse-checkout set tools *> $gl
    if ($LASTEXITCODE -ne 0) { Get-Content $gl; Die "could not get the converter source" }
  }
  Ok "converter source: $src"
  if (-not (Test-Path (Join-Path $base "config.json"))) {
    Say "Qwen 4 35B-A3B config + tokenizer (a few MB from $BASE_REPO)"
    $hl = Join-Path $Dir "hf.log"; $env:HF_HUB_DISABLE_PROGRESS_BARS = "1"
    & $py -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_dir=sys.argv[2], allow_patterns=['*.json', 'tokenizer-compat/*'])" $BASE_REPO $base *> $hl
    if ($LASTEXITCODE -ne 0) { Get-Content $hl; Die "could not download the Qwen 4 config from Hugging Face" }
  }
  Ok "base config: $base"

  Push-Location $src
  try {
    Say "converting the model (CPU, a few minutes) -> $out"
    & $py -m tools.convert --model $base --recipe qwen3_8_flash_next_gguf --components $comps @srcs `
        --device cpu --rows-per-chunk 65536 --name qwen4-35b-a3b --proposal --out $out
    if ($LASTEXITCODE -ne 0) { Die "the converter stopped - see the lines above" }
    Say "converting the n-gram table -> $tout"
    & $py -m tools.convert --model $base --recipe qwen3_8_flash_next_gguf --components ngram --source "ngram=$tsrc" `
        --device cpu --rows-per-chunk 65536 --out $tout
    if ($LASTEXITCODE -ne 0) { Die "the converter stopped - see the lines above" }
  } finally { Pop-Location }
  Write-Host ""
  Ok "done. Start it with:"
  $v = ""; if ($Mmproj) { $v = " -Vision" }
  Write-Host "   .\ninfer-easy.ps1 run -Model `"$out`" -Table `"$tout`"$v"
  Write-Host "   (in your apps the model is called `"qwen4-35b-a3b`"; change it with -Id NAME)"
}

switch ($Command.ToLower()) {
  "check"   { Check }
  "models"  { Check; Show-Models }
  "run"     { Run }
  "convert" { Convert-Model }
  default   { $h = Get-Content $PSCommandPath; $end = [array]::IndexOf($h, "#>"); $h[1..($end - 1)] | ForEach-Object { Write-Host $_ } }
}
