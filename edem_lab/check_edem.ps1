param([string]$Exe = "")
$ErrorActionPreference = "Stop"
if ($Exe) {
    $item = Get-Item -LiteralPath $Exe
    if ($item.PSIsContainer -or $item.Extension -ne ".exe") { throw "Expected path to an EDEM executable" }
    $item | Select-Object FullName, @{Name="Version";Expression={$_.VersionInfo.ProductVersion}}
    exit 0
}
$roots = foreach ($drive in Get-PSDrive -PSProvider FileSystem) {
    foreach ($folder in "Program Files\Altair","Altair","Program Files\Siemens") {
        $dir = Join-Path $drive.Root $folder
        if (Test-Path -LiteralPath $dir) { $dir }
    }
}
$found = @(Get-Command edem.exe -ErrorAction SilentlyContinue | ForEach-Object Source)
foreach ($dir in $roots) {
    $found += @(Get-ChildItem -LiteralPath $dir -Filter "edem*.exe" -File -Recurse -ErrorAction SilentlyContinue | ForEach-Object FullName)
}
if (!$found) { Write-Output "No EDEM executable found on PATH or in standard locations. Use -Exe for a custom path."; exit 1 }
$found | Sort-Object -Unique
