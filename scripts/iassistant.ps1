# Free or restore the GPU memory held by the IAssistant BLE bridge (~3 GB).
# Uses IAssistant's own control_panel start/stop, so its status file stays correct.
#   powershell -File scripts\iassistant.ps1 off
#   powershell -File scripts\iassistant.ps1 on
#   powershell -File scripts\iassistant.ps1 status
param([ValidateSet('on','off','status')][string]$Action = 'status')
$dir = 'C:\Users\atakan\Documents\GitHub\IAssistant\bridge_app'
$py  = 'C:\Users\atakan\anaconda3\python.exe'
$fn  = @{ on = 'start_bridge()'; off = 'stop_bridge()'; status = 'bridge_state()' }[$Action]
Push-Location $dir
try { & $py -c "import control_panel as c; print(c.$fn)" } finally { Pop-Location }
