. "$PSScriptRoot\common.ps1"
Show-Cmd "Zadanie 4: Ostatnio uruchamiane polecenia z wiersza polecen (historia PSReadLine)" 'Get-Content (Get-PSReadLineOption).HistorySavePath -Tail 20'
$h = Get-Content (Get-PSReadLineOption).HistorySavePath -Tail 20
$i = 1; $h | ForEach-Object { "{0,3}  {1}" -f $i++, $_ } | Out-Host
Show-Cmd "`nOkno Uruchom (Win+R) - RunMRU:" 'Get-ItemProperty HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\RunMRU'
$r = Get-ItemProperty HKCU:\Software\Microsoft\Windows\CurrentVersion\Explorer\RunMRU -ErrorAction SilentlyContinue
if ($r) { $r.PSObject.Properties | Where-Object { $_.Name -match '^[a-z]$' } | ForEach-Object { "  {0}: {1}" -f $_.Name, ($_.Value -replace '\1$','') } | Out-Host } else { "  (brak wpisow)" }
