# Operator harness: one mouse click into the app's speed field (no typing), then one on an empty panel area, so the
# app recomputes the green's pace from the current speed value. Screen coordinates for the maximised app window
# (1920x1080). Restores the cursor afterwards. Runs in the interactive session via the CynLR-ClickSpeed task.
Add-Type @"
using System; using System.Runtime.InteropServices;
public class M {
  [DllImport("user32.dll")] public static extern bool SetCursorPos(int x, int y);
  [DllImport("user32.dll")] public static extern bool GetCursorPos(out P p);
  [DllImport("user32.dll")] public static extern void mouse_event(uint f, uint x, uint y, uint d, IntPtr e);
  public struct P { public int X, Y; }
  public static void Click(int x, int y) { SetCursorPos(x, y); System.Threading.Thread.Sleep(80);
    mouse_event(0x0002, 0, 0, 0, IntPtr.Zero); System.Threading.Thread.Sleep(60); mouse_event(0x0004, 0, 0, 0, IntPtr.Zero); }
}
"@
$p = New-Object M+P; [M]::GetCursorPos([ref]$p) | Out-Null
[M]::Click(390, 273)
Start-Sleep -Milliseconds 400
[M]::Click(190, 235)
[M]::SetCursorPos($p.X, $p.Y) | Out-Null
"clicked $(Get-Date -Format s)" | Out-File C:\CynLR\click_speed.log -Encoding utf8
