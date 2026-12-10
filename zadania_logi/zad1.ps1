. "$PSScriptRoot\common.ps1"
Show-Cmd "Zadanie 1: Ostatnio zalogowani uzytkownicy i daty logowania" 'Get-LocalUser | Where LastLogon | Sort LastLogon -Desc | Select Name, Enabled, LastLogon'
Get-LocalUser | Where-Object LastLogon | Sort-Object LastLogon -Descending | Select-Object Name, Enabled, LastLogon | Format-Table -AutoSize | Out-Host
Show-Cmd "Profile uzytkownikow - ostatnie uzycie:" 'Get-CimInstance Win32_UserProfile | Where LocalPath -like "C:\Users\*" | Select LocalPath, LastUseTime, Loaded'
Get-CimInstance Win32_UserProfile | Where-Object LocalPath -like 'C:\Users\*' | Sort-Object LastUseTime -Descending | Select-Object LocalPath, LastUseTime, Loaded | Format-Table -AutoSize | Out-Host
Show-Cmd "Aktualnie zalogowany uzytkownik:" '(Get-CimInstance Win32_ComputerSystem).UserName'
(Get-CimInstance Win32_ComputerSystem).UserName
