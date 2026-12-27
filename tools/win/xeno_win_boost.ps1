<#
.SYNOPSIS
    XENO Windows Boost Toolkit (menu, audit, WSL2 cap, NTFS LZX, safe RAM trim, ProjFS build/mount).
.DESCRIPTION
    Dry-run by default for every mutating action. Pass -Apply to execute changes.
    Works standalone (without git clone) for menu, audit, wsl-config, lzx, lzx-undo, trim, and projfs-enable.
    Compatible with Windows PowerShell 5.1 and PowerShell 7+.
#>
[CmdletBinding()]
param(
    [ValidateSet('menu', 'audit', 'wsl-config', 'lzx', 'lzx-undo', 'trim', 'build', 'projfs-check', 'projfs-enable', 'projfs-pack', 'projfs-mount')]
    [string]$Action = 'menu',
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

$ScriptPath = $MyInvocation.MyCommand.Path
$ScriptDir = if (-not [string]::IsNullOrWhiteSpace($ScriptPath)) {
    Split-Path -Parent $ScriptPath
} else {
    (Get-Location).Path
}

$RepoRoot = $null
$BuildDir = $null
$repoCandidates = @(
    (Join-Path $ScriptDir '..\..'),
    $ScriptDir,
    (Get-Location).Path
)
foreach ($cand in $repoCandidates) {
    try {
        $resolved = (Resolve-Path -LiteralPath $cand -ErrorAction Stop).Path
        if (Test-Path -LiteralPath (Join-Path $resolved 'osfs\win\xeno_projfs.c') -PathType Leaf) {
            $RepoRoot = $resolved
            $BuildDir = Join-Path $RepoRoot 'build_win'
            break
        }
    } catch {
        # Ignore invalid or inaccessible probe path.
    }
}

function Write-Utf8NoBom {
    param(
        [Parameter(Mandatory = $true)][string]$TargetPath,
        [Parameter(Mandatory = $true)][string]$Text
    )
    $resolved = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($TargetPath)
    $enc = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($resolved, $Text, $enc)
}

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

function Confirm-Yes {
    param([Parameter(Mandatory = $true)][string]$Prompt)
    $ans = Read-Host "$Prompt (y/N)"
    if ($null -eq $ans) { return $false }
    return ($ans.Trim() -match '^(y|yes|o|oui)$')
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

    $procs = @(Get-Process | Sort-Object -Property WorkingSet64 -Descending)
    Write-Host "`n--- Top 15 Processes (WorkingSet MB) ---" -ForegroundColor Yellow
    $top15 = @($procs | Select-Object -First 15 Name, Id,
        @{Name = 'WS_MB'; Expression = { [math]::Round($_.WorkingSet64 / 1MB, 1) } },
        @{Name = 'Priv_MB'; Expression = { [math]::Round($_.PrivateMemorySize64 / 1MB, 1) } })
    $top15 | Format-Table -AutoSize

    Write-Host '--- Top 10 Process Groups (Total WS MB) ---' -ForegroundColor Yellow
    $groups = @($procs | Group-Object -Property Name | ForEach-Object {
        $ws = ($_.Group | Measure-Object -Property WorkingSet64 -Sum).Sum
        $pv = ($_.Group | Measure-Object -Property PrivateMemorySize64 -Sum).Sum
        [PSCustomObject]@{
            Name    = $_.Name
            Count   = $_.Count
            WS_MB   = [math]::Round($ws / 1MB, 1)
            Priv_MB = [math]::Round($pv / 1MB, 1)
        }
    } | Sort-Object -Property WS_MB -Descending | Select-Object -First 10)
    $groups | Format-Table -AutoSize

    $cpuName = 'Unknown CPU'
    $load = 0
    $curClk = 0
    $maxClk = 0
    $cpu = Get-CimInstance -ClassName Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($null -ne $cpu) {
        if ($null -ne $cpu.Name) { $cpuName = [string]$cpu.Name }
        if ($null -ne $cpu.LoadPercentage) { $load = [int]$cpu.LoadPercentage }
        if ($null -ne $cpu.CurrentClockSpeed) { $curClk = [int]$cpu.CurrentClockSpeed }
        if ($null -ne $cpu.MaxClockSpeed) { $maxClk = [int]$cpu.MaxClockSpeed }
    }
    $plan = ''
    if (Get-Command powercfg.exe -ErrorAction SilentlyContinue) {
        $oldEap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $planOut = & powercfg.exe /getactivescheme 2>$null
            if ($null -ne $planOut) { $plan = ($planOut -join ' ').Trim() }
        } catch {
            $plan = ''
        } finally {
            $ErrorActionPreference = $oldEap
        }
    }
    Write-Host ("CPU: {0} | Load: {1}% | Clock: {2} / {3} MHz" -f $cpuName, $load, $curClk, $maxClk)
    if (-not [string]::IsNullOrWhiteSpace($plan)) { Write-Host ("Power Plan: {0}" -f $plan) }

    $drives = @(Get-CimInstance -ClassName Win32_LogicalDisk -Filter 'DriveType=3' -ErrorAction SilentlyContinue | ForEach-Object {
        $tot = [math]::Round($_.Size / 1GB, 1)
        $fre = [math]::Round($_.FreeSpace / 1GB, 1)
        $pct = if ($_.Size -gt 0) { [math]::Round(($_.FreeSpace / $_.Size) * 100, 1) } else { 0 }
        [PSCustomObject]@{ Drive = $_.DeviceID; FreeGB = $fre; TotalGB = $tot; FreePct = $pct; Low = ($pct -lt 15) }
    })
    Write-Host "`n--- Fixed Drives ---" -ForegroundColor Yellow
    if ($drives.Count -gt 0) { $drives | Format-Table -AutoSize }

    $wslProcs = @($procs | Where-Object { $_.Name -match '^Vmmem' })
    $wslMB = 0
    if ($wslProcs.Count -gt 0) {
        $wslSum = ($wslProcs | Measure-Object -Property WorkingSet64 -Sum).Sum
        if ($null -ne $wslSum) { $wslMB = [math]::Round($wslSum / 1MB, 1) }
    }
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
    if (-not [string]::IsNullOrWhiteSpace($suFolder) -and (Test-Path $suFolder)) {
        $suFiles = @(Get-ChildItem -Path $suFolder -File -ErrorAction SilentlyContinue)
    }
    Write-Host ("Startup entries: {0} registry + {1} folder item(s)" -f $startup.Count, $suFiles.Count)

    $projDll = Test-Path -LiteralPath (Join-Path $env:SystemRoot 'System32\ProjectedFSLib.dll')
    Write-Host ("ProjFS DLL present: {0}" -f $projDll)
    if ($null -ne $RepoRoot) {
        Write-Host ("Mode: repo ({0})" -f $RepoRoot)
    } else {
        Write-Host 'Mode: standalone (clone https://github.com/bahira/xeno.git for C99/ProjFS builds)'
    }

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
        $jsonText = $report | ConvertTo-Json -Depth 5
        Write-Utf8NoBom -TargetPath $JsonOut -Text $jsonText
        Write-Host ("Saved JSON report (UTF-8 no BOM) to {0}" -f $JsonOut)
    }
}

function Invoke-WslConfig {
    param(
        [bool]$DoApply = $false,
        [bool]$DoRestartWsl = $false,
        [string]$ConfigPath = ''
    )
    $hostGB = Get-HostRamGB
    $memGB = if ($WslMemoryGB -gt 0) { $WslMemoryGB } else { Get-SafeWslMemoryGB -HostGB $hostGB }
    $cfgPath = if (-not [string]::IsNullOrWhiteSpace($ConfigPath)) {
        $ConfigPath
    } else {
        Join-Path $env:USERPROFILE '.wslconfig'
    }
    $sections = [ordered]@{}
    $curSec = ''

    if (Test-Path -LiteralPath $cfgPath -PathType Leaf) {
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
    if (-not $DoApply) {
        Write-Host '[DRY-RUN] Pass -Apply to write .wslconfig (UTF-8 no BOM, timestamped backup if existing).' -ForegroundColor Yellow
        return
    }
    if (Test-Path -LiteralPath $cfgPath -PathType Leaf) {
        $ts = (Get-Date).ToString('yyyyMMdd_HHmmss')
        $bak = "$cfgPath.bak.$ts"
        Copy-Item -LiteralPath $cfgPath -Destination $bak -Force
        Write-Host ("Backup saved: {0}" -f $bak)
    }
    Write-Utf8NoBom -TargetPath $cfgPath -Text $content
    Write-Host "Updated $cfgPath (UTF-8 no BOM)." -ForegroundColor Green
    if ($DoRestartWsl) {
        if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {
            Write-Host 'Running: wsl.exe --shutdown'
            $oldEap = $ErrorActionPreference
            $ErrorActionPreference = 'Continue'
            try {
                & wsl.exe --shutdown
            } finally {
                $ErrorActionPreference = $oldEap
            }
        } else {
            Write-Host 'wsl.exe not found on this host; skipping shutdown.' -ForegroundColor Yellow
        }
    } else {
        Write-Host 'Tip: pass -RestartWsl (or run `wsl --shutdown`) to apply the new cap immediately.'
    }
}

function Invoke-Lzx {
    param(
        [string]$TargetPath = '',
        [switch]$Undo,
        [bool]$DoApply = $false
    )
    if (-not (Test-LzxAllowedPath -TargetPath $TargetPath)) {
        throw "Refusing path '$TargetPath'. Provide an existing non-root, non-system, non-Temp directory."
    }
    $full = (Resolve-Path -LiteralPath $TargetPath).Path
    $files = @(Get-ChildItem -LiteralPath $full -Recurse -File -ErrorAction SilentlyContinue)
    $bytes = 0
    if ($files.Count -gt 0) {
        $m = $files | Measure-Object -Property Length -Sum
        if ($null -ne $m.Sum) { $bytes = $m.Sum }
    }
    $mb = [math]::Round($bytes / 1MB, 1)

    Write-Host ("Target: {0} | Files: {1} | Apparent size: {2} MiB" -f $full, $files.Count, $mb) -ForegroundColor Cyan
    if ($Undo) {
        Write-Host ("Command: compact /u /s:`"{0}`" /a /i /exe *" -f $full)
        Write-Host ("Command: compact /u /s:`"{0}`" /a /i *" -f $full)
    } else {
        Write-Host ("Command: compact /c /s:`"{0}`" /a /i /exe:lzx *" -f $full)
    }
    if (-not $DoApply) {
        Write-Host '[DRY-RUN] Pass -Apply to run NTFS LZX compression/decompression.' -ForegroundColor Yellow
        return
    }

    $errHits = 0
    $oldEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    Push-Location -LiteralPath $full
    try {
        & compact.exe /q /s /a '*' | Select-Object -Last 6
        if ($Undo) {
            & compact.exe /u /s /a /i /exe '*'
            & compact.exe /u /s /a /i '*'
        } else {
            $compOut = @(& compact.exe /c /s /a /i /exe:lzx '*' 2>&1)
            foreach ($line in $compOut) {
                $s = "$line"
                Write-Host $s
                if ($s -match '\[ERR\]') { $errHits++ }
            }
        }
        & compact.exe /q /s /a '*' | Select-Object -Last 6
    } finally {
        $ErrorActionPreference = $oldEap
        Pop-Location
    }

    if (-not $Undo -and $errHits -gt 0) {
        $drv = $full.Substring(0, 2)
        $fs = ''
        try {
            $disk = Get-CimInstance -ClassName Win32_LogicalDisk -Filter "DeviceID='$drv'" -ErrorAction SilentlyContinue
            if ($null -ne $disk -and $null -ne $disk.FileSystem) { $fs = [string]$disk.FileSystem }
        } catch {
            $fs = ''
        }
        if (-not [string]::IsNullOrWhiteSpace($fs) -and $fs -ine 'NTFS') {
            Write-Host ("Hint: NTFS LZX requires an NTFS volume (target {0} is {1})." -f $drv, $fs) -ForegroundColor Yellow
        } else {
            Write-Host ("Hint: {0} file(s) returned [ERR] (locked file, or WOF filter not attached to {1}). If unlocked on NTFS, run as Admin: fltmc attach Wof {1}" -f $errHits, $drv) -ForegroundColor Yellow
        }
    }
}

function Invoke-TrimFallback {
    param([bool]$DoApply = $false)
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
    public static bool TrimProcess(IntPtr hProcess) {
        return SetProcessWorkingSetSizeEx(hProcess, new IntPtr(-1), new IntPtr(-1), 0);
    }
}
'@
    if (-not ('XenoWinMem' -as [type])) { Add-Type -TypeDefinition $sig -Language CSharp }
    $deny = @('System', 'Registry', 'smss', 'csrss', 'wininit', 'services', 'lsass', 'svchost', 'dwm', 'explorer', 'MsMpEng', 'SecurityHealthService', 'Memory Compression', 'Vmmem', 'VmmemWSL', 'xeno_win_trim')
    $allow = @('chrome', 'msedge', 'firefox', 'brave', 'Code', 'Cursor', 'Antigravity', 'Teams', 'ms-teams', 'Discord', 'Slack', 'Spotify', 'Notion', 'Obsidian', 'electron')
    $useList = if (-not [string]::IsNullOrWhiteSpace($Targets)) {
        @($Targets.Split(',') | ForEach-Object { $_.Trim() -replace '\.exe$', '' } | Where-Object { $_ -ne '' })
    } else {
        $allow
    }
    $fgPid = [uint32]0
    try {
        [void][XenoWinMem]::GetWindowThreadProcessId([XenoWinMem]::GetForegroundWindow(), [ref]$fgPid)
    } catch {
        $fgPid = [uint32]0
    }
    $selfPid = [uint32]$PID
    $minBytes = [int64]$MinMB * 1MB
    $totalBefore = [int64]0
    $totalAfter = [int64]0
    $count = 0
    $trimmedCount = 0
    foreach ($p in @(Get-Process | Sort-Object -Property WorkingSet64 -Descending)) {
        if ($p.Id -eq $fgPid -or $p.Id -eq $selfPid -or $p.WorkingSet64 -lt $minBytes) { continue }
        if ($deny -contains $p.Name) { continue }
        if (-not ($useList -contains $p.Name)) { continue }
        $before = $p.WorkingSet64
        $totalBefore += $before
        $count++
        if ($DoApply) {
            try {
                $ok = [XenoWinMem]::TrimProcess($p.Handle)
                if ($ok) {
                    $p.Refresh()
                    $after = $p.WorkingSet64
                    $totalAfter += $after
                    $trimmedCount++
                    Write-Host ("  TRIM {0} (pid={1}): {2} -> {3} MiB" -f $p.Name, $p.Id, [math]::Round($before / 1MB, 1), [math]::Round($after / 1MB, 1))
                } else {
                    $totalAfter += $before
                    Write-Host ("  SKIP (access denied) {0} (pid={1}): {2} MiB" -f $p.Name, $p.Id, [math]::Round($before / 1MB, 1))
                }
            } catch {
                $totalAfter += $before
                Write-Host ("  SKIP (access denied) {0} (pid={1}): {2} MiB" -f $p.Name, $p.Id, [math]::Round($before / 1MB, 1))
            }
        } else {
            Write-Host ("  CAND {0} (pid={1}): {2} MiB" -f $p.Name, $p.Id, [math]::Round($before / 1MB, 1))
        }
    }
    if ($DoApply) {
        Write-Host ("Summary: trimmed {0}/{1} processes | WS {2} -> {3} MiB" -f $trimmedCount, $count, [math]::Round($totalBefore / 1MB, 1), [math]::Round($totalAfter / 1MB, 1))
    } else {
        Write-Host ("[DRY-RUN] {0} candidate processes ({1} MiB WS). Pass -Apply to trim." -f $count, [math]::Round($totalBefore / 1MB, 1)) -ForegroundColor Yellow
    }
    Write-Host 'Note: trimmed pages move to Windows Memory Compression / Standby / Pagefile.'
}

function Invoke-Trim {
    param([bool]$DoApply = $false)
    if ($null -ne $BuildDir) {
        $exe = Join-Path $BuildDir 'xeno_win_trim.exe'
        if (Test-Path -LiteralPath $exe -PathType Leaf) {
            $argsList = @('--trim', '--min-mb', "$MinMB")
            if (-not [string]::IsNullOrWhiteSpace($Targets)) { $argsList += @('--targets', $Targets) }
            if ($DoApply) { $argsList += '--apply' }
            & $exe @argsList
            return
        }
    }
    Invoke-TrimFallback -DoApply $DoApply
}

function Invoke-Build {
    if ($null -eq $RepoRoot) {
        throw 'C99 build requires a local bahira/xeno clone (osfs\win\xeno_projfs.c not found). Run: git clone https://github.com/bahira/xeno.git'
    }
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
    param(
        [Parameter(Mandatory = $true)][string]$Sub,
        [bool]$DoApply = $false
    )
    if ($Sub -eq 'enable') {
        $cmd = 'Enable-WindowsOptionalFeature -Online -FeatureName Client-ProjFS -NoRestart'
        Write-Host ("Command: {0}" -f $cmd)
        if (-not $DoApply) {
            Write-Host '[DRY-RUN] Run in elevated PowerShell with -Apply to enable Client-ProjFS.' -ForegroundColor Yellow
            return
        }
        if (-not (Test-IsAdmin)) { throw 'Administrator privileges required to enable Client-ProjFS.' }
        Enable-WindowsOptionalFeature -Online -FeatureName Client-ProjFS -NoRestart
        return
    }

    $exe = $null
    $exeCandidates = @()
    if ($null -ne $BuildDir) { $exeCandidates += (Join-Path $BuildDir 'xeno_projfs.exe') }
    $exeCandidates += (Join-Path $ScriptDir 'xeno_projfs.exe')
    foreach ($ec in $exeCandidates) {
        if (Test-Path -LiteralPath $ec -PathType Leaf) {
            $exe = $ec
            break
        }
    }
    if ($null -eq $exe) {
        if ($null -ne $RepoRoot) {
            Invoke-Build
            $exe = Join-Path $BuildDir 'xeno_projfs.exe'
        } else {
            throw 'xeno_projfs.exe not found. Clone https://github.com/bahira/xeno.git and run -Action build.'
        }
    }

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

function Invoke-MenuWslStep {
    Invoke-WslConfig -DoApply $false -DoRestartWsl $false
    if (Confirm-Yes -Prompt 'Apply this .wslconfig (creates timestamped backup if existing)?') {
        Invoke-WslConfig -DoApply $true -DoRestartWsl $false
        if (Get-Command wsl.exe -ErrorAction SilentlyContinue) {
            if (Confirm-Yes -Prompt 'Run wsl --shutdown now to apply the new cap immediately?') {
                $oldEap = $ErrorActionPreference
                $ErrorActionPreference = 'Continue'
                try {
                    & wsl.exe --shutdown
                } finally {
                    $ErrorActionPreference = $oldEap
                }
            }
        }
    } else {
        Write-Host 'Skipped .wslconfig update.'
    }
}

function Invoke-MenuTrimStep {
    Invoke-Trim -DoApply $false
    if (Confirm-Yes -Prompt 'Trim these idle candidate processes now?') {
        Invoke-Trim -DoApply $true
    } else {
        Write-Host 'Skipped RAM trim.'
    }
}

function Invoke-MenuLzxStep {
    $candidates = @(
        (Join-Path $env:USERPROFILE '.cache'),
        (Join-Path $env:LOCALAPPDATA 'pip\cache'),
        (Join-Path $env:LOCALAPPDATA 'uv\cache'),
        (Join-Path $env:USERPROFILE '.cargo\registry'),
        (Join-Path $env:USERPROFILE '.npm'),
        (Join-Path $env:LOCALAPPDATA 'NuGet\v3-cache'),
        (Join-Path $env:USERPROFILE '.gradle\caches')
    )
    $existing = @()
    foreach ($c in $candidates) {
        if (-not [string]::IsNullOrWhiteSpace($c) -and (Test-LzxAllowedPath -TargetPath $c)) {
            $existing += $c
        }
    }
    Write-Host "`nDetected cold cache folders:" -ForegroundColor Cyan
    for ($i = 0; $i -lt $existing.Count; $i++) {
        Write-Host ("  [{0}] {1}" -f ($i + 1), $existing[$i])
    }
    $raw = Read-Host 'Enter folder number or full directory path (blank to cancel)'
    if ([string]::IsNullOrWhiteSpace($raw)) {
        Write-Host 'Cancelled.'
        return
    }
    $raw = $raw.Trim().Trim('"')
    $chosen = $raw
    $num = 0
    if ([int]::TryParse($raw, [ref]$num) -and $num -ge 1 -and $num -le $existing.Count) {
        $chosen = $existing[$num - 1]
    }
    if (-not (Test-LzxAllowedPath -TargetPath $chosen)) {
        Write-Host ("Refusing path '{0}'. Provide an existing non-root, non-system, non-Temp directory." -f $chosen) -ForegroundColor Red
        return
    }
    Invoke-Lzx -TargetPath $chosen -DoApply $false
    if (Confirm-Yes -Prompt 'Compress this folder with NTFS LZX?') {
        Invoke-Lzx -TargetPath $chosen -DoApply $true
    } else {
        Write-Host 'Skipped NTFS LZX compression.'
    }
}

function Invoke-MenuLzxUndoStep {
    $raw = Read-Host 'Enter full directory path to uncompress (blank to cancel)'
    if ([string]::IsNullOrWhiteSpace($raw)) {
        Write-Host 'Cancelled.'
        return
    }
    $chosen = $raw.Trim().Trim('"')
    if (-not (Test-LzxAllowedPath -TargetPath $chosen)) {
        Write-Host ("Refusing path '{0}'. Provide an existing non-root, non-system, non-Temp directory." -f $chosen) -ForegroundColor Red
        return
    }
    Invoke-Lzx -TargetPath $chosen -Undo -DoApply $false
    if (Confirm-Yes -Prompt 'Undo NTFS LZX compression on this folder?') {
        Invoke-Lzx -TargetPath $chosen -Undo -DoApply $true
    } else {
        Write-Host 'Skipped NTFS LZX undo.'
    }
}

function Invoke-Menu {
    Invoke-Audit
    $isRedirected = $false
    try { $isRedirected = [Console]::IsInputRedirected } catch { $isRedirected = $false }
    if ($isRedirected -or -not [Environment]::UserInteractive) {
        Write-Host "`nNon-interactive shell detected. Use -Action audit|wsl-config|trim|lzx|lzx-undo|build|projfs-check" -ForegroundColor Yellow
        return
    }

    while ($true) {
        Write-Host "`n=== XENO Windows Boost Menu ===" -ForegroundColor Cyan
        Write-Host '  [1] Re-run system bottleneck audit (read-only)'
        Write-Host '  [2] Cap WSL2 RAM (.wslconfig preview + confirm)'
        Write-Host '  [3] Safe idle RAM trim (preview + confirm)'
        Write-Host '  [4] NTFS LZX compress a cold cache/model folder (preview + confirm)'
        Write-Host '  [5] Undo NTFS LZX compression on a folder (preview + confirm)'
        Write-Host '  [6] Guided boost (runs [2] then [3] with confirmation)'
        Write-Host '  [7] Build C99 binaries & check ProjFS (requires repo clone)'
        Write-Host '  [Q] Quit'
        $choice = Read-Host 'Select option'
        if ($null -eq $choice) { break }
        $choice = $choice.Trim().ToUpperInvariant()
        try {
            switch ($choice) {
                '1' { Invoke-Audit }
                '2' { Invoke-MenuWslStep }
                '3' { Invoke-MenuTrimStep }
                '4' { Invoke-MenuLzxStep }
                '5' { Invoke-MenuLzxUndoStep }
                '6' {
                    Invoke-MenuWslStep
                    Invoke-MenuTrimStep
                }
                '7' {
                    if ($null -ne $RepoRoot) {
                        Invoke-Build
                        Invoke-ProjFs -Sub 'check'
                    } else {
                        Write-Host 'Standalone mode: run `git clone https://github.com/bahira/xeno.git` to build C99/ProjFS binaries.' -ForegroundColor Yellow
                    }
                }
                'Q' { return }
                default { Write-Host 'Unknown option. Choose 1-7 or Q.' -ForegroundColor Yellow }
            }
        } catch {
            Write-Host ("Error: {0}" -f $_.Exception.Message) -ForegroundColor Red
        }
    }
}

switch ($Action) {
    'menu'          { Invoke-Menu }
    'audit'         { Invoke-Audit }
    'wsl-config'    { Invoke-WslConfig -DoApply $Apply.IsPresent -DoRestartWsl $RestartWsl.IsPresent -ConfigPath $Path }
    'lzx'           { Invoke-Lzx -TargetPath $Path -DoApply $Apply.IsPresent }
    'lzx-undo'      { Invoke-Lzx -TargetPath $Path -Undo -DoApply $Apply.IsPresent }
    'trim'          { Invoke-Trim -DoApply $Apply.IsPresent }
    'build'         { Invoke-Build }
    'projfs-check'  { Invoke-ProjFs -Sub 'check' -DoApply $Apply.IsPresent }
    'projfs-enable' { Invoke-ProjFs -Sub 'enable' -DoApply $Apply.IsPresent }
    'projfs-pack'   { Invoke-ProjFs -Sub 'pack' -DoApply $Apply.IsPresent }
    'projfs-mount'  { Invoke-ProjFs -Sub 'mount' -DoApply $Apply.IsPresent }
}
