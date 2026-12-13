# XENO - 1-command reproducible CPU-only benchmark harness (Windows)
#   powershell -ExecutionPolicy Bypass -File bench_repro.ps1 [-Rebuild] [-Verbose]
# Compiles missing binaries (gcc required), runs 4 verification suites, prints a summary.
param([switch]$Rebuild, [switch]$ShowLogs)
$ErrorActionPreference = 'Continue'
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force bin | Out-Null
$logDir = Join-Path $env:TEMP 'xeno_repro'
New-Item -ItemType Directory -Force $logDir | Out-Null
$total = [Diagnostics.Stopwatch]::StartNew()

$cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
Write-Host "XENO reproducible benchmark | CPU: $cpu | CPU-only, no GPU" -ForegroundColor Cyan

$benches = @(
  @{ Name='XPv4 CPU (in-RAM)';   Src='benchmarks/bench_xpv4_cpu.c';      Exe='bin/bench_xpv4_cpu.exe' },
  @{ Name='XPv4 mmap 1M/2M';     Src='benchmarks/bench_xpv4_mmap.c';     Exe='bin/bench_xpv4_mmap.exe' },
  @{ Name='Vocab Horizon LM-head'; Src='benchmarks/bench_vocab_horizon.c'; Exe='bin/bench_vocab_horizon.exe' }
)
$results = @()

function Get-Misses($text) {
  $n = 0
  $pat = '(?i)\b[a-z0-9_]*misses\s*[=:]\s*(\d+)|\b(\d+)\s*/\s*\d+\s+(?:[a-z0-9_]+\s+)?misses\b|\b(\d+)\s+misses\b'
  foreach ($m in [regex]::Matches($text, $pat)) {
    for ($i = 1; $i -le 3; $i++) {
      if ($m.Groups[$i].Success) { $n += [int]$m.Groups[$i].Value; break }
    }
  }
  return $n
}
function Get-Speedups($text) {
  $v = [regex]::Matches($text, '(\d+(?:\.\d+)?)\s*[x\u00d7]') | ForEach-Object { [double]$_.Groups[1].Value } | Where-Object { $_ -ge 1.5 -and $_ -lt 5000 }
  if ($v) { return ('peak {0:N2}x' -f ($v | Measure-Object -Maximum).Maximum) } else { return '-' }
}

foreach ($b in $benches) {
  if ($Rebuild -or -not (Test-Path $b.Exe)) {
    Write-Host "[build] $($b.Exe) ..." -ForegroundColor Yellow
    & gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -std=c99 -Icore $b.Src -o $b.Exe -lm 2>&1 | Out-Host
    if ($LASTEXITCODE -ne 0) { $results += [pscustomobject]@{Suite=$b.Name; Status='BUILD-FAIL'; Misses='?'; Time='-'; Headline='-'}; continue }
  }
  Write-Host "[run]   $($b.Exe) ..." -ForegroundColor Yellow
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $out = (& $b.Exe 2>&1 | Out-String)
  $rc = $LASTEXITCODE; $sw.Stop()
  $out | Set-Content (Join-Path $logDir (([IO.Path]::GetFileName($b.Exe)) + '.log'))
  if ($ShowLogs) { Write-Host $out }
  $miss = Get-Misses $out
  $ok = ($rc -eq 0) -and ($miss -eq 0) -and ($out -notmatch '(?m)\bFAIL\b')
  $results += [pscustomobject]@{Suite=$b.Name; Status=$(if($ok){'PASS'}else{'FAIL'}); Misses=$miss; Time=('{0:N1}s' -f $sw.Elapsed.TotalSeconds); Headline=(Get-Speedups $out)}
}

# Python xeno_py XPv4 integration test (auto-build native DLL if missing)
$dllOk = $true
if ($Rebuild -or -not (Test-Path 'core/xeno_xpv4.dll')) {
  Write-Host "[build] core/xeno_xpv4.dll ..." -ForegroundColor Yellow
  & gcc -O3 -march=native -ffp-contract=off -fopenmp -Wall -Wextra -std=c99 -shared -Icore core/xeno_xpv4_dll.c -o core/xeno_xpv4.dll -lm 2>&1 | Out-Host
  if ($LASTEXITCODE -ne 0) { $dllOk = $false }
}
Write-Host "[run]   python tests/test_xeno_py_xpv4.py ..." -ForegroundColor Yellow
$py = Get-Command python -ErrorAction SilentlyContinue
if (-not $py) { $py = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $dllOk) {
  $results += [pscustomobject]@{Suite='xeno_py XPv4 (Python)'; Status='BUILD-FAIL'; Misses='?'; Time='-'; Headline='-'}
} elseif ($py) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  $out = (& $py.Source tests/test_xeno_py_xpv4.py 2>&1 | Out-String)
  $rc = $LASTEXITCODE; $sw.Stop()
  $out | Set-Content (Join-Path $logDir 'test_xeno_py_xpv4.log')
  if ($ShowLogs) { Write-Host $out }
  $miss = Get-Misses $out
  $ok = ($rc -eq 0) -and ($miss -eq 0) -and ($out -match 'ALL TESTS PASSED')
  $results += [pscustomobject]@{Suite='xeno_py XPv4 (Python)'; Status=$(if($ok){'PASS'}else{'FAIL'}); Misses=$miss; Time=('{0:N1}s' -f $sw.Elapsed.TotalSeconds); Headline=(Get-Speedups $out)}
} else {
  $results += [pscustomobject]@{Suite='xeno_py XPv4 (Python)'; Status='SKIP (no python)'; Misses='?'; Time='-'; Headline='-'}
}

$total.Stop()
Write-Host ""
Write-Host "================ XENO VERIFIED SUMMARY ================" -ForegroundColor Cyan
$results | Format-Table Suite, Status, Misses, Time, Headline -AutoSize | Out-Host
$bad = @($results | Where-Object { $_.Status -ne 'PASS' }).Count
Write-Host ("Total wall time: {0:N1}s | logs: {1}" -f $total.Elapsed.TotalSeconds, $logDir)
if ($bad -eq 0) { Write-Host "ALL $($results.Count) SUITES VERIFIED - 0 misses, bit-exact vs oracle" -ForegroundColor Green; exit 0 }
else { Write-Host "$bad SUITE(S) NOT VERIFIED - rerun with -ShowLogs" -ForegroundColor Red; exit 1 }
