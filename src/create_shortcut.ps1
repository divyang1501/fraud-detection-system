$WshShell = New-Object -ComObject WScript.Shell
$DesktopPath = [System.Environment]::GetFolderPath('Desktop')
$ShortcutPath = Join-Path $DesktopPath "FraudGuard AI.lnk"
$Shortcut = $WshShell.CreateShortcut($ShortcutPath)
$Shortcut.TargetPath = "C:\Users\Shruti Solanki\Desktop\Fraud Detection\start_project.bat"
$Shortcut.WorkingDirectory = "C:\Users\Shruti Solanki\Desktop\Fraud Detection"
$Shortcut.IconLocation = "imageres.dll,231" # A nice lock/shield icon
$Shortcut.Save()
Write-Host "Shortcut created at $ShortcutPath"
