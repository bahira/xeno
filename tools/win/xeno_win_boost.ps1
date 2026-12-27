<#
.SYNOPSIS
    XENO Windows Boost Toolkit (audit, WSL2 cap, NTFS LZX, safe RAM trim, ProjFS build/mount).
.DESCRIPTION
    Dry-run by default for every mutating action. Pass -Apply to execute changes.
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
#>
[CmdletBinding()]
param(
    [ValidateSet('audit', 'wsl-config', 'lzx', 'lzx-undo', 'trim', 'build', 'projfs-check', 'projfs-enable', 'projfs-pack', 'projfs-mount')]
    [string]$Action = 'audit',
    [string]$Path = '',
    [string]$SourceDir = '',
    [string]$MountDir = '',
    [string]$JsonOut = '',
    [int]$WslMemoryGB = 0,
    [int]$WslSwapGB = 2,
    [int]$MinMB = 150,
    [int]$WindowMB = 64,
    [int]$PageKB = 64,
    [string]$Targets = '',
    [switch]$Apply,
    [switch]$RestartWsl
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir '..\..')).Path
$BuildDir = Join-Path $RepoRoot 'build_win'

function Test-IsAdmin {
    $id = [Security.Principal.WindowsIdentity]::GetCurrent()
    $p = New-Object Security.Principal.WindowsPrincipal($id)
    return $p.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-HostRamGB {
    $cs = Get-CimInstance -ClassName Win32_ComputerSystem
    return [math]::Round(($cs.TotalPhysicalMemory / 1GB), 1)
}

function Get-SafeWslMemoryGB {
    param([double]$HostGB)
    if ($HostGB -le 16.5) { return 4 }
    if ($HostGB -le 32.5) { return 6 }
    return 8
}

function Test-LzxAllowedPath {
    param([string]$TargetPath)
    if ([string]::IsNullOrWhiteSpace($TargetPath)) { return $false }
    if (-not (Test-Path -LiteralPath $TargetPath -PathType Container)) { return $false }
    $full = (Resolve-Path -LiteralPath $TargetPath).Path.TrimEnd('\')
    if ($full -match '^[A-Za-z]:$') { return $false }
    $blocked = @(
        $env:SystemRoot,
        $env:ProgramFiles,
        ${env:ProgramFiles(x86)},
        $env:ProgramData,
        $env:TEMP,
        $env:TMP
    ) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    foreach ($b in $blocked) {
        $bf = $b.TrimEnd('\')
        if ($full -ieq $bf -or $full.StartsWith("$bf\", [System.StringComparison]::OrdinalIgnoreCase)) {
            return $false
        }
    }
    return $true
}

function Invoke-Audit {
    Write-Host '=== XENO Windows System Bottleneck Audit ===' -ForegroundColor Cyan
    $os = Get-CimInstance -ClassName Win32_OperatingSystem
    $totalRamMB = [math]::Round($os.TotalVisibleMemorySize / 1KB, 0)
    $freeRamMB = [math]::Round($os.FreePhysicalMemory / 1KB, 0)
    $usedRamMB = $totalRamMB - $freeRamMB
    $ramPct = [math]::Round(($usedRamMB / [math]::Max($totalRamMB, 1)) * 100, 1)
    $totalVirtMB = [math]::Round($os.TotalVirtualMemorySize / 1KB, 0)
    $freeVirtMB = [math]::Round($os.FreeVirtualMemory / 1KB, 0)
    $commitMB = $totalVirtMB - $freeVirtMB

    Write-Host ("RAM:    {0} / {1} MiB used ({2}%) | Free: {3} MiB" -f $usedRamMB, $totalRamMB, $ramPct, $freeRamMB)
    Write-Host ("Commit: {0} / {1} MiB (RAM + Pagefile)" -f $commitMB, $totalVirtMB)

    $procs = Get-Process | Sort-Object -Property WorkingSet64 -Descending
    Write-Host "`n--- Top 15 Processes (WorkingSet MB) ---" -ForegroundColor Yellow
    $top15 = $procs | Select-Object -First 15 Name, Id,
        @{Name='WS_MB'; Expression={[math]::Round($_.WorkingSet64 / 1MB, 1)}},
        @{Name='Priv_MB'; Expression={[math]::Round($_.PrivateMemorySize64 / 1MB, 1)}}
    $top15 | Format-Table -AutoSize

    Write-Host '--- Top 10 Process Groups (Total WS MB) ---' -ForegroundColor Yellow
    $groups = $procs | Group-Object -Property Name | ForEach-Object {
        $ws = ($_.Group | Measure-Object -Property WorkingSet64 -Sum).Sum
        $pv = ($_.Group | Measure-Object -Property PrivateMemorySize64 -Sum).Sum
        [PSCustomObject]@{
            Name    = $_.Name
            Count   = $_.Count
            WS_MB   = [math]::Round($ws / 1MB, 1)
            Priv_MB = [math]::Round($pv / 1MB, 1)
        }
    } | Sort-Object -Property WS_MB -Descending | Select-Object -First 10
    $groups | Format-Table -AutoSize

    $cpu = Get-CimInstance -ClassName Win32_Processor | Select-Object -First 1
    $load = $cpu.LoadPercentage
    $curClk = $cpu.CurrentClockSpeed
    $maxClk = $cpu.MaxClockSpeed
    $plan = (powercfg /getactivescheme 2>$null)
    Write-Host ("CPU: {0} | Load: {1}% | Clock: {2} / {3} MHz" -f $cpu.Name, $load, $curClk, $maxClk)
    if ($plan) { Write-Host ("Power Plan: {0}" -f $plan) }

    $drives = Get-CimInstance -ClassName Win32_LogicalDisk -Filter 'DriveType=3' | ForEach-Object {
        $tot = [math]::Round($_.Size / 1GB, 1)
        $fre = [math]::Round($_.FreeSpace / 1GB, 1)
        $pct = if ($_.Size -gt 0) { [math]::Round(($_.FreeSpace / $_.Size) * 100, 1) } else { 0 }
        [PSCustomObject]@{ Drive = $_.DeviceID; FreeGB = $fre; TotalGB = $tot; FreePct = $pct; Low = ($pct -lt 15) }
    }
    Write-Host "`n--- Fixed Drives ---" -ForegroundColor Yellow
    $drives | Format-Table -AutoSize

    $wslProcs = @($procs | Where-Object { $_.Name -match '^Vmmem' })
    $wslMB = if ($wslProcs.Count -gt 0) { [math]::Round((($wslProcs | Measure-Object -Property WorkingSet64 -Sum).Sum) / 1MB, 1) } else { 0 }
    $wslCfgPath = Join-Path $env:USERPROFILE '.wslconfig'
    $wslCfgExists = Test-Path -LiteralPath $wslCfgPath
    Write-Host ("WSL2: Vmmem={0} MiB | .wslconfig exists={1} ({2})" -f $wslMB, $wslCfgExists, $wslCfgPath)

    $startup = @()
    foreach ($rp in @('HKCU:\Software\Microsoft\Windows\CurrentVersion\Run', 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Run')) {
        if (Test-Path $rp) {
            $props = Get-ItemProperty -Path $rp
            foreach ($prop in $props.PSObject.Properties) {
                if ($prop.Name -notmatch '^PS') {
                    $startup += [PSCustomObject]@{ Scope = $rp; Name = $prop.Name }
                }
            }
        }
    }
    $suFolder = [Environment]::GetFolderPath('Startup')
    $suFiles = @()
    if (Test-Path $suFolder) { $suFiles = @(Get-ChildItem -Path $suFolder -File -ErrorAction SilentlyContinue) }
    Write-Host ("Startup entries: {0} registry + {1} folder item(s)" -f $startup.Count, $suFiles.Count)

    $projDll = Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\ProjectedFSLib.dll')
    Write-Host ("ProjFS DLL present: {0}" -f $projDll)

    $notes = @()
    if ($ramPct -ge 80) { $notes += "High RAM pressure ($ramPct% used): trim idle apps, cap WSL2, or use XENO-Browser for reading tabs." }
    if ($wslMB -gt 4096) { $notes += "WSL2 uses $wslMB MiB: run -Action wsl-config -Apply (and -RestartWsl when ready)." }
    foreach ($d in $drives) {
        if ($d.Low) { $notes += "Low disk space on $($d.Drive) ($($d.FreePct)% free): run -Action lzx on large cold cache/model folders." }
    }
    if ($maxClk -gt 0 -and $curClk -lt ($maxClk * 0.65) -and $load -ge 50) {
        $notes += "Possible CPU throttling (clock $curClk MHz < 65% of $maxClk MHz at $load% load)."
    }
    if ($notes.Count -eq 0) { $notes += 'No critical bottleneck flagged by thresholds.' }

    Write-Host "`n--- Bottleneck Summary ---" -ForegroundColor Cyan
    foreach ($n in $notes) { Write-Host ("- {0}" -f $n) }

    if (-not [string]::IsNullOrWhiteSpace($JsonOut)) {
        $report = [PSCustomObject]@{
            timestamp       = (Get-Date).ToString('o')
            ram_used_mb     = $usedRamMB
            ram_total_mb    = $totalRamMB
            ram_pct         = $ramPct
            commit_mb       = $commitMB
            cpu_load_pct    = $load
            cpu_clock_mhz   = $curClk
            cpu_max_mhz     = $maxClk
            wsl_vmmem_mb    = $wslMB
            wslconfig_found = $wslCfgExists
            projfs_dll      = $projDll
            top_groups      = $groups
            drives          = $drives
            notes           = $notes
        }
        $report | ConvertTo-Json -Depth 5 | Set-Content -Path $JsonOut -Encoding UTF8
        Write-Host ("Saved JSON report to {0}" -f $JsonOut)
    }
}

function Invoke-WslConfig {
    $hostGB = Get-HostRamGB
    $memGB = if ($WslMemoryGB -gt 0) { $WslMemoryGB } else { Get-SafeWslMemoryGB -HostGB $hostGB }
    $cfgPath = Join-Path $env:USERPROFILE '.wslconfig'
    $sections = [ordered]@{}
    $curSec = ''

    if (Test-Path -LiteralPath $cfgPath) {
        foreach ($line in (Get-Content -LiteralPath $cfgPath)) {
            $trim = $line.Trim()
            if ($trim -match '^\[([^\]]+)\]$') {
                $curSec = $Matches[1].ToLowerInvariant()
                if (-not $sections.Contains($curSec)) { $sections[$curSec] = [ordered]@{} }
            } elseif ($trim -match '^([^#;=]+?)\s*=\s*(.*)$' -and $curSec -ne '') {
                $k = $Matches[1].Trim()
                $v = $Matches[2].Trim()
                $sections[$curSec][$k] = $v
            }
        }
    }
    if (-not $sections.Contains('wsl2')) { $sections['wsl2'] = [ordered]@{} }
    if (-not $sections.Contains('experimental')) { $sections['experimental'] = [ordered]@{} }
    $sections['wsl2']['memory'] = "${memGB}GB"
    $sections['wsl2']['swap'] = "${WslSwapGB}GB"
    $sections['experimental']['autoMemoryReclaim'] = 'gradual'
    $sections['experimental']['sparseVhd'] = 'true'

    $lines = @()
    foreach ($sec in $sections.Keys) {
        $lines += "[$sec]"
        foreach ($k in $sections[$sec].Keys) {
            $lines += "$k=$($sections[$sec][$k])"
        }
        $lines += ''
    }
    $content = ($lines -join "`r`n")

    Write-Host ("Target file: {0} (Host RAM: {1} GB -> WSL cap: {2} GB, swap: {3} GB)" -f $cfgPath, $hostGB, $memGB, $WslSwapGB) -ForegroundColor Cyan
    Write-Host $content
    if (-not $Apply) {
        Write-Host '[DRY-RUN] Pass -Apply to write .wslconfig (creates timestamped backup if existing).' -ForegroundColor Yellow
        return
    }
    if (Test-Path -LiteralPath $cfgPath) {
        $ts = (Get-Date).ToString('yyyyMMdd_HHmmss')
        $bak = "$cfgPath.bak.$ts"
        Copy-Item -LiteralPath $cfgPath -Destination $bak -Force
        Write-Host ("Backup saved: {0}" -f $bak)
    }
    Set-Content -LiteralPath $cfgPath -Value $content -Encoding UTF8
    Write-Host "Updated $cfgPath." -ForegroundColor Green
    if ($RestartWsl) {
        Write-Host 'Running: wsl --shutdown'
        & wsl.exe --shutdown
    } else {
        Write-Host 'Tip: pass -RestartWsl (or run `wsl --shutdown`) to apply the new cap immediately.'
    }
}

function Invoke-Lzx {
    param([switch]$Undo)
    if (-not (Test-LzxAllowedPath -TargetPath $Path)) {
        throw "Refusing path '$Path'. Provide an existing non-root, non-system, non-Temp directory."
    }
    $full = (Resolve-Path -LiteralPath $Path).Path
    $files = @(Get-ChildItem -LiteralPath $full -Recurse -File -ErrorAction SilentlyContinue)
    $bytes = ($files | Measure-Object -Property Length -Sum).Sum
    if ($null -eq $bytes) { $bytes = 0 }
    $mb = [math]::Round($bytes / 1MB, 1)
    $flag = if ($Undo) { '/u' } else { '/c' }
    $algo = if ($Undo) { @() } else { @('/exe:lzx') }
    $cmdText = if ($Undo) { "compact /u /s /a /i `"$full`"" } else { "compact /c /s /a /i /exe:lzx `"$full`"" }

    Write-Host ("Target: {0} | Files: {1} | Apparent size: {2} MiB" -f $full, $files.Count, $mb) -ForegroundColor Cyan
    Write-Host ("Command: {0}" -f $cmdText)
    if (-not $Apply) {
        Write-Host '[DRY-RUN] Pass -Apply to run NTFS LZX compression/decompression.' -ForegroundColor Yellow
        return
    }
    & compact.exe /q "$full" | Select-Object -Last 6
    $argsList = @($flag, '/s', '/a', '/i') + $algo + @($full)
    & compact.exe @argsList
    & compact.exe /q "$full" | Select-Object -Last 6
}

function Invoke-TrimFallback {
    $sig = @'
using System;
using System.Runtime.InteropServices;
public static class XenoWinMem {
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern bool SetProcessWorkingSetSizeEx(IntPtr hProcess, IntPtr minSize, IntPtr maxSize, uint flags);
    [DllImport("user32.dll")]
    public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")]
    public static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
}
'@
    if (-not ('XenoWinMem' -as [type])) { Add-Type -TypeDefinition $sig -Language CSharp }
    $deny = @('System','Registry','smss','csrss','wininit','services','lsass','svchost','dwm','explorer','MsMpEng','SecurityHealthService','Memory Compression','Vmmem','VmmemWSL')
    $allow = @('chrome','msedge','firefox','brave','Code','Cursor','Antigravity','Teams','ms-teams','Discord','Slack','Spotify','Notion','Obsidian','electron')
    $useList = if (-not [string]::IsNullOrWhiteSpace($Targets)) {
        @($Targets.Split(',') | ForEach-Object { $_.Trim() -replace '\.exe$','' } | Where-Object { $_ -ne '' })
    } else {
        $allow
    }
    $fgPid = [uint32]0
    [void][XenoWinMem]::GetWindowThreadProcessId([XenoWinMem]::GetForegroundWindow(), [ref]$fgPid)
    $selfPid = [uint32]$PID
    $minBytes = [int64]$MinMB * 1MB
    $totalBefore = [int64]0
    $totalAfter = [int64]0
    $count = 0
    foreach ($p in (Get-Process | Sort-Object -Property WorkingSet64 -Descending)) {
        if ($p.Id -eq $fgPid -or $p.Id -eq $selfPid -or $p.WorkingSet64 -lt $minBytes) { continue }
        if ($deny -contains $p.Name) { continue }
        if (-not ($useList -contains $p.Name)) { continue }
        $before = $p.WorkingSet64
        $totalBefore += $before
        $count++
        if ($Apply) {
            try {
                [void][XenoWinMem]::SetProcessWorkingSetSizeEx($p.Handle, [IntPtr](-1), [IntPtr](-1), 0)
                $p.Refresh()
                $totalAfter += $p.WorkingSet64
                Write-Host ("  TRIM {0} (pid={1}): {2} -> {3} MiB" -f $p.Name, $p.Id, [math]::Round($before/1MB,1), [math]::Round($p.WorkingSet64/1MB,1))
            } catch {
                $totalAfter += $before
            }
        } else {
            Write-Host ("  CAND {0} (pid={1}): {2} MiB" -f $p.Name, $p.Id, [math]::Round($before/1MB,1))
        }
    }
    if ($Apply) {
        Write-Host ("Summary: trimmed {0} processes | WS {1} -> {2} MiB" -f $count, [math]::Round($totalBefore/1MB,1), [math]::Round($totalAfter/1MB,1))
    } else {
        Write-Host ("[DRY-RUN] {0} candidate processes ({1} MiB WS). Pass -Apply to trim." -f $count, [math]::Round($totalBefore/1MB,1)) -ForegroundColor Yellow
    }
    Write-Host 'Note: trimmed pages move to Windows Memory Compression / Standby / Pagefile.'
}

function Invoke-Trim {
    $exe = Join-Path $BuildDir 'xeno_win_trim.exe'
    if (Test-Path -LiteralPath $exe) {
        $argsList = @('--trim', '--min-mb', "$MinMB")
        if (-not [string]::IsNullOrWhiteSpace($Targets)) { $argsList += @('--targets', $Targets) }
        if ($Apply) { $argsList += '--apply' }
        & $exe @argsList
        return
    }
    Invoke-TrimFallback
}

function Invoke-Build {
    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null
    $gcc = Get-Command gcc -ErrorAction SilentlyContinue
    $cl = Get-Command cl -ErrorAction SilentlyContinue
    if ($gcc) {
        Write-Host ("Building with gcc: {0}" -f $gcc.Source) -ForegroundColor Cyan
        & gcc -std=c99 -O2 -Wall -Wextra -Werror (Join-Path $RepoRoot 'tools\win\xeno_win_trim.c') -o (Join-Path $BuildDir 'xeno_win_trim.exe') -lpsapi
        & gcc -std=c99 -O2 -Wall -Wextra -Werror "-I$(Join-Path $RepoRoot 'core')" "-I$(Join-Path $RepoRoot 'osfs\win')" -c (Join-Path $RepoRoot 'osfs\win\xeno_projfs.c') -o (Join-Path $BuildDir 'xeno_projfs.o')
        & gcc -O2 -mavx2 -mbmi2 -mfma "-I$(Join-Path $RepoRoot 'core')" -c (Join-Path $RepoRoot 'osfs\win\xeno_lazy.c') -o (Join-Path $BuildDir 'xeno_lazy.o')
        & gcc (Join-Path $BuildDir 'xeno_projfs.o') (Join-Path $BuildDir 'xeno_lazy.o') -o (Join-Path $BuildDir 'xeno_projfs.exe') -lm
        & gcc -O2 -mavx2 -mbmi2 -mfma "-I$(Join-Path $RepoRoot 'core')" (Join-Path $RepoRoot 'osfs\win\test_xeno_lazy.c') (Join-Path $RepoRoot 'osfs\win\xeno_lazy.c') -o (Join-Path $BuildDir 'test_xeno_lazy.exe') -lm
        Write-Host ("Built binaries in {0}" -f $BuildDir) -ForegroundColor Green
        return
    }
    if ($cl) {
        Write-Host ("Building with MSVC cl: {0}" -f $cl.Source) -ForegroundColor Cyan
        & cl /nologo /O2 /W4 (Join-Path $RepoRoot 'tools\win\xeno_win_trim.c') "/Fe:$(Join-Path $BuildDir 'xeno_win_trim.exe')" psapi.lib user32.lib
        & cl /nologo /O2 /W4 "/I$(Join-Path $RepoRoot 'core')" "/I$(Join-Path $RepoRoot 'osfs\win')" (Join-Path $RepoRoot 'osfs\win\xeno_projfs.c') (Join-Path $RepoRoot 'osfs\win\xeno_lazy.c') "/Fe:$(Join-Path $BuildDir 'xeno_projfs.exe')"
        & cl /nologo /O2 /W4 "/I$(Join-Path $RepoRoot 'core')" (Join-Path $RepoRoot 'osfs\win\test_xeno_lazy.c') (Join-Path $RepoRoot 'osfs\win\xeno_lazy.c') "/Fe:$(Join-Path $BuildDir 'test_xeno_lazy.exe')"
        Write-Host ("Built binaries in {0}" -f $BuildDir) -ForegroundColor Green
        return
    }
    throw 'Neither MinGW gcc nor MSVC cl was found on PATH.'
}

function Invoke-ProjFs {
    param([string]$Sub)
    $exe = Join-Path $BuildDir 'xeno_projfs.exe'
    if ($Sub -eq 'enable') {
        $cmd = 'Enable-WindowsOptionalFeature -Online -FeatureName Client-ProjFS -NoRestart'
        Write-Host ("Command: {0}" -f $cmd)
        if (-not $Apply) {
            Write-Host '[DRY-RUN] Run in elevated PowerShell with -Apply to enable Client-ProjFS.' -ForegroundColor Yellow
            return
        }
        if (-not (Test-IsAdmin)) { throw 'Administrator privileges required to enable Client-ProjFS.' }
        Enable-WindowsOptionalFeature -Online -FeatureName Client-ProjFS -NoRestart
        return
    }
    if (-not (Test-Path -LiteralPath $exe)) { Invoke-Build }
    switch ($Sub) {
        'check' { & $exe check }
        'pack' {
            if ([string]::IsNullOrWhiteSpace($SourceDir) -or [string]::IsNullOrWhiteSpace($Path)) {
                throw 'Specify -SourceDir <raw_dir> and -Path <xlp_dir>.'
            }
            & $exe pack $SourceDir $Path $PageKB
        }
        'mount' {
            if ([string]::IsNullOrWhiteSpace($Path) -or [string]::IsNullOrWhiteSpace($MountDir)) {
                throw 'Specify -Path <xlp_dir> and -MountDir <mount_root>.'
            }
            & $exe mount $Path $MountDir --window-mb $WindowMB
        }
    }
}

switch ($Action) {
    'audit'         { Invoke-Audit }
    'wsl-config'    { Invoke-WslConfig }
    'lzx'           { Invoke-Lzx }
    'lzx-undo'      { Invoke-Lzx -Undo }
    'trim'          { Invoke-Trim }
    'build'         { Invoke-Build }
    'projfs-check'  { Invoke-ProjFs -Sub 'check' }
    'projfs-enable' { Invoke-ProjFs -Sub 'enable' }
    'projfs-pack'   { Invoke-ProjFs -Sub 'pack' }
    'projfs-mount'  { Invoke-ProjFs -Sub 'mount' }
}
