# Installs or removes the head tracker for this Windows user. No administrator rights needed.
#   Install.cmd              what most people want: double-click it
#   Install.cmd uninstall    takes it off again
param([ValidateSet('install', 'uninstall')][string]$What = 'install', [string]$To = (Join-Path $HOME 'headtrack'))
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'      # its progress bar makes downloads many times slower
[Net.ServicePointManager]::SecurityProtocol = 'Tls12'
$To = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($To)      # the full path, whatever was typed
$py = Join-Path $To '.venv\Scripts\python.exe'

if (Get-Process TrackIR -ErrorAction SilentlyContinue | Where-Object { $_.Path -like "$To\*" }) {
    throw 'The head tracker is running. Close it, then run this again.'
}

$ours = "$To\.headtrack"                      # marks the folder as this program's to change
if ($What -eq 'uninstall') {
    if (-not (Test-Path "$To\app\headtrack")) { "Nothing is installed in $To."; exit }
    if (Test-Path $py) { & $py "$PSScriptRoot\install.py" uninstall --to $To }
    if ((Read-Host "Delete it from $To too, with your settings and what it learned of your face? (y/n)") -eq 'y') {
        # only what it put there, in case that folder holds something of yours
        'app', '.venv', 'python', 'tools', 'cache', 'models', 'game', 'ovcache', 'config.json', 'profile.npz',
        'movement.npy', 'headtrack.log', '.headtrack' | ForEach-Object { Join-Path $To $_ } | Where-Object { Test-Path $_ } | Remove-Item -Recurse -Force
        if (-not (Get-ChildItem -Force $To)) { Remove-Item $To; 'Deleted.' } else { "Deleted. $To has other files in it, which were left." }
    }
    exit
}

if ($env:PROCESSOR_ARCHITECTURE -ne 'AMD64' -or [Environment]::OSVersion.Version.Build -lt 17763) {
    throw 'This needs 64-bit Windows 10 (version 1809 or later) or Windows 11, on an Intel or AMD processor.'
}
if (-not (Test-Path "$env:SystemRoot\System32\msvcp140.dll")) {        # most games install this; the networks need it
    throw "This needs Microsoft's Visual C++ runtime. Install https://aka.ms/vs/17/release/vc_redist.x64.exe, then run this again."
}

if ((Test-Path $To) -and (Get-ChildItem -Force $To) -and -not ((Test-Path $ours) -or (Test-Path "$To\app\headtrack\__main__.py"))) {
    throw "$To already has something else in it. Move that, or choose another folder: Install.cmd install -To C:\some\folder"
}
New-Item -ItemType Directory -Force $To | Out-Null
New-Item -ItemType File -Force $ours | Out-Null

# uv fetches Python and the libraries. Everything stays inside $To, so removing that folder removes all of it.
New-Item -ItemType Directory -Force "$To\tools" | Out-Null
$uv = "$To\tools\uv.exe"
$version, $sha = '0.14.0', '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
if (-not (Test-Path $uv) -or (& $uv --version) -notlike "uv $version*") {
    'Fetching uv, which fetches the rest...'
    $zip = "$To\tools\uv.zip"
    Invoke-WebRequest -UseBasicParsing "https://github.com/astral-sh/uv/releases/download/$version/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha) { throw 'uv: the download is not the file this was tested with.' }
    Expand-Archive -Force $zip "$To\tools"
    Remove-Item $zip
}
$env:UV_PYTHON_INSTALL_DIR = "$To\python"
$env:UV_CACHE_DIR = "$To\cache"
function Check($doing) { if ($LASTEXITCODE) { throw "$doing failed (see above). Running this again is safe." } }

if (-not (Test-Path $py)) {
    'Fetching Python...'
    & $uv venv --quiet --python 3.12 --python-preference only-managed "$To\.venv"; Check 'Fetching Python'
}
'Fetching the libraries (about 400 MB, a few minutes)...'
& $uv pip install --quiet --python $py -r "$PSScriptRoot\requirements.txt"; Check 'Fetching the libraries'
& $py "$PSScriptRoot\install.py" install --to $To; Check 'Installing'
Remove-Item -Recurse -Force "$To\cache" -ErrorAction SilentlyContinue
''
'Done. Double-click "Head tracking" on your Desktop to start.'
