$Host.UI.RawUI.WindowTitle = "ZADANIE_" + [IO.Path]::GetFileNameWithoutExtension($MyInvocation.PSCommandPath)
Start-Sleep 2
mode con: cols=160 lines=48
$Host.UI.RawUI.BackgroundColor='Black'; Clear-Host
function Show-Cmd($t,$c){ Write-Host $t -ForegroundColor Cyan; Write-Host ("PS> " + $c) -ForegroundColor Yellow }
