# Impide que Windows se suspenda mientras llama-server este abierto.
# Lo lanza common.bat en segundo plano; no cambia el plan de energia.
# La pantalla si puede apagarse; solo se bloquea la suspension del sistema.
Add-Type -Namespace Win32 -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
$ES_CONTINUOUS      = [uint32]2147483648
$ES_SYSTEM_REQUIRED = [uint32]1
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS -bor $ES_SYSTEM_REQUIRED) | Out-Null

# Esperar hasta 60 s a que arranque llama-server
$waited = 0
while (-not (Get-Process llama-server -ErrorAction SilentlyContinue) -and $waited -lt 60) {
    Start-Sleep -Seconds 2; $waited += 2
}
# Mantener despierto mientras exista algun llama-server
while (Get-Process llama-server -ErrorAction SilentlyContinue) {
    Start-Sleep -Seconds 15
}
# Al salir el proceso, Windows libera el bloqueo automaticamente
[Win32.Power]::SetThreadExecutionState($ES_CONTINUOUS) | Out-Null
