param([int[]]$Tasks = 1..4)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System; using System.Runtime.InteropServices;
public class W {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr h);
  [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr h, int c);
  [DllImport("user32.dll")] public static extern bool MoveWindow(IntPtr h, int x, int y, int w, int hh, bool r);
  [DllImport("user32.dll")] public static extern bool PostMessage(IntPtr h, uint m, IntPtr w, IntPtr l);
  [DllImport("user32.dll", CharSet=CharSet.Unicode)] public static extern IntPtr FindWindow(string c, string t);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[W]::SetProcessDPIAware() | Out-Null
$dir = $PSScriptRoot
foreach ($i in $Tasks) {
  $title = "ZADANIE_zad$i"
  $p = Start-Process powershell.exe -ArgumentList "-NoProfile -NoExit -ExecutionPolicy Bypass -File `"$dir\zad$i.ps1`"" -WorkingDirectory $env:USERPROFILE -PassThru
  $h = [IntPtr]::Zero
  foreach ($t in 1..40) { $h = [W]::FindWindow([NullString]::Value, $title); if ($h -ne [IntPtr]::Zero) { break }; Start-Sleep -Milliseconds 250 }
  if ($h -eq [IntPtr]::Zero) { "nie znaleziono okna $title"; continue }
  [W]::ShowWindow($h, 1) | Out-Null
  [W]::MoveWindow($h, 40, 40, 1500, 900, $true) | Out-Null
  [W]::SetForegroundWindow($h) | Out-Null
  Start-Sleep 4
  $r = New-Object W+RECT; [W]::GetWindowRect($h, [ref]$r) | Out-Null
  $bmp = New-Object Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
  $g = [Drawing.Graphics]::FromImage($bmp)
  $g.CopyFromScreen($r.L, $r.T, 0, 0, $bmp.Size)
  $bmp.Save("$dir\zadanie$i.png", [Drawing.Imaging.ImageFormat]::Png)
  $g.Dispose(); $bmp.Dispose()
  [W]::PostMessage($h, 0x0010, [IntPtr]::Zero, [IntPtr]::Zero) | Out-Null
  Start-Sleep 1
  Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
  "zadanie$i.png zapisane ($($r.R - $r.L)x$($r.B - $r.T))"
}
