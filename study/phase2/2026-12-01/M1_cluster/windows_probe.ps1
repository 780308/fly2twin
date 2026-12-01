$ErrorActionPreference = 'Stop'
$rows = foreach ($aliasName in @('bastion','gpu4090','gpu5090','gpu6000')) {
    $options = & ssh -G $aliasName 2>$null | Select-String '^(hostname|port|user|proxyjump) ' | ForEach-Object { $_.Line }
    $resolveExit = $LASTEXITCODE
    $hostnameLine = $options | Where-Object { $_ -like 'hostname *' } | Select-Object -First 1
    $address = ($hostnameLine -split ' ',2)[1]
    $tcp = Test-NetConnection -ComputerName $address -Port 22 -InformationLevel Quiet -WarningAction SilentlyContinue
    $reply = & ssh -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes -o ClearAllForwardings=yes $aliasName hostname
    [PSCustomObject]@{ alias=$aliasName; resolved=$options; resolve_exit=$resolveExit; tcp22_direct=$tcp; ssh_exit=$LASTEXITCODE; hostname=$reply }
}
$rows | ConvertTo-Json -Depth 4 | Tee-Object -FilePath fly2twin-windows-network.json
