# XENO Windows Toolkit (`tools/win/` + `osfs/win/xeno_projfs.c`)

Two complementary components for Windows dev machines:

- **Option A — Zero-SDK Windows ProjFS VFS (`osfs/win/xeno_projfs_abi.h`, `osfs/win/xeno_projfs.c`)**:
  clean-room MIT C99 ABI matching Microsoft Learn `ProjectedFSLib.h`, dynamic `LoadLibraryW("ProjectedFSLib.dll")`,
  bounded-RAM LRU cache over untouched `osfs/win/xeno_lazy.c` (`XLP1` page containers), unblocking [`#10`](https://github.com/bahira/xeno/issues/10) for MinGW-w64 and MSVC builds.
- **Option B — `xeno-win-boost` (`tools/win/xeno_win_boost.ps1`, `tools/win/xeno_win_trim.c`)**:
  full bottleneck audit, backed-up `.wslconfig` memory cap, safe NTFS `LZX` compression, foreground-safe idle working-set trimmer, and build/ProjFS helpers.

All mutating actions are **dry-run by default** and require `-Apply` / `--apply`.

## Quickstart (1-line standalone, no git clone required)

```powershell
iwr -UseBasicParsing https://raw.githubusercontent.com/bahira/xeno/main/tools/win/xeno_win_boost.ps1 -OutFile "$env:USERPROFILE\Desktop\xeno_win_boost.ps1"; powershell -ExecutionPolicy Bypass -File "$env:USERPROFILE\Desktop\xeno_win_boost.ps1"
```

Running `xeno_win_boost.ps1` with no arguments opens the guided interactive menu (`-Action menu`: runs the audit first, then offers `.wslconfig` cap, safe RAM trim, NTFS `LZX` compress/undo, guided boost, and repo build/ProjFS check with explicit `y/N` confirmation before every mutation). `.wslconfig` and `-JsonOut` are written in **UTF-8 without BOM** (Windows PowerShell 5.1 `Set-Content -Encoding UTF8` emits a BOM that breaks WSL2's `[wsl2]` parser), and `lzx-undo` invokes both `compact /u ... /exe *` and `compact /u ... *` so WOF/LZX files are actually decompressed.

## Quickstart (PowerShell, inside `bahira/xeno` clone)

```powershell
git pull

# 0. Interactive guided menu (default when no -Action is passed)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1

# 1. Read-only system bottleneck audit (RAM, Commit, CPU clock, disks, WSL2, startup, ProjFS)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action audit

# 2. Cap WSL2 VmmemWSL (auto 4/6/8 GB, timestamped .wslconfig backup)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action wsl-config
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action wsl-config -Apply -RestartWsl

# 3. Transparent kernel NTFS LZX compression for large cold folders (caches, SDKs, models)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action lzx -Path "D:\models"
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action lzx -Path "D:\models" -Apply
# Revert:
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action lzx-undo -Path "D:\models" -Apply

# 4. Safe idle RAM trim (protects system/WSL/foreground PID; browsers/Electron allowlist)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action trim
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action trim -Apply -MinMB 150

# 5. Build native C99 binaries into build_win\ (auto-detects MinGW gcc or MSVC cl)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action build
.\build_win\xeno_projfs.exe self-test
.\build_win\xeno_win_trim.exe --self-test
.\build_win\xeno_win_trim.exe --list

# 6. Enable & mount Windows ProjFS (run in elevated PowerShell; may require reboot once)
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action projfs-enable -Apply
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action projfs-check
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action projfs-pack -SourceDir "D:\raw_models" -Path "D:\xlp_models" -PageKB 64
powershell -ExecutionPolicy Bypass -File tools\win\xeno_win_boost.ps1 -Action projfs-mount -Path "D:\xlp_models" -MountDir "D:\mnt_models" -WindowMB 64
```

## Honest Limits

- **`xeno_projfs.exe mount` status:** `unverified_needs_elevated_windows` — compile, x86_64 ABI layout assertions, and portable `self-test` run on Linux ASan/UBSan + `windows-latest` CI, but `Client-ProjFS` feature activation and live mounting require an elevated Windows host.
- **ProjFS hydration semantics:** unopened virtual files occupy 0 B in the mount root; once read, ProjFS hydrates the accessed bytes into NTFS placeholder files on disk while the backing `.xlp` store remains compressed and the provider's decoded RAM stays bounded by `--window-mb`.
- **Working-set trimming (`SetProcessWorkingSetSizeEx`):** moves inactive pages to Windows Memory Compression / Standby / Pagefile — it does not create physical RAM. Real RSS wins come from capping WSL2, switching heavy reading tabs to `bahira/xeno-browser` (`XVM v1`), and closing/restarting leaking processes.
- **Do not run `lzx` on** root drives (`C:\`), Windows system folders, `Program Files`, `Temp`, or heavily written databases/VM disks (refused by `Test-LzxAllowedPath`).
- **`osfs/win/xeno_lazy.c` untouched:** preserves 12/12 MD5 cross-repo parity with `bahira/xeno-osfs`.
