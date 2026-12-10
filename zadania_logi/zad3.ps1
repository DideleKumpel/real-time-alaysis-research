. "$PSScriptRoot\common.ps1"
Show-Cmd "Zadanie 3: Ostatnio zmodyfikowane pliki w katalogach uzytkownika (Documents, Desktop, Downloads)" 'Get-ChildItem "$env:USERPROFILE\Documents","$env:USERPROFILE\Desktop","$env:USERPROFILE\Downloads" -Recurse -Depth 3 -File | Sort LastWriteTime -Desc | Select -First 25 LastWriteTime, Length, FullName'
Get-ChildItem "$env:USERPROFILE\Documents","$env:USERPROFILE\Desktop","$env:USERPROFILE\Downloads" -Recurse -Depth 3 -File -ErrorAction SilentlyContinue |
  Where-Object { $_.FullName -notmatch '[\\/](\.git|node_modules|__pycache__|\.venv|venv)[\\/]' } |
  Sort-Object LastWriteTime -Descending | Select-Object -First 25 LastWriteTime, Length, FullName | Format-Table -AutoSize | Out-Host
