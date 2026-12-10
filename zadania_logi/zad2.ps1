. "$PSScriptRoot\common.ps1"
Show-Cmd "Zadanie 2: Ostatnie zdarzenia logowania/wylogowania z dziennika (System, Winlogon 7001=logon, 7002=logoff)" 'Get-WinEvent -FilterHashtable @{LogName="System"; ProviderName="Microsoft-Windows-Winlogon"; Id=7001,7002} -MaxEvents 20'
Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-Winlogon'; Id=7001,7002} -MaxEvents 20 |
  Select-Object TimeCreated,
    @{n='Zdarzenie';e={ if($_.Id -eq 7001){'Logowanie'}else{'Wylogowanie'} }}, Id,
    @{n='Uzytkownik';e={ $sid=$_.Properties[1].Value; try{ $sid.Translate([Security.Principal.NTAccount]).Value }catch{ "$sid" } }} |
  Format-Table -AutoSize | Out-Host
