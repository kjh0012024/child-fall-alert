param([string]$Adb = 'adb')

$ErrorActionPreference = 'Stop'
$package = 'org.fallalert.demo'
$secret = Read-Host 'GPU pairing string (use the phone-accessible host and port)' -AsSecureString
$pairing = [System.Net.NetworkCredential]::new('', $secret).Password.Trim()
try {
    if ($pairing -cnotmatch '^([\d.]+):(\d{1,5})/[0-9a-f]{64}/[0-9a-f]{32}$' -or
        [int]$Matches[2] -notin 1..65535) {
        throw 'Invalid pairing string.'
    }
    & $Adb shell run-as $package mkdir -p files
    if ($LASTEXITCODE -ne 0) { throw 'Connect one authorized phone with the debug APK installed.' }
    # Send the secret via stdin. Only publish the new file once transfer succeeds.
    $pairing | & $Adb shell -T run-as $package tee files/gpu-connection.new > $null
    if ($LASTEXITCODE -ne 0) { throw 'Pairing transfer failed.' }
    & $Adb shell run-as $package mv files/gpu-connection.new files/gpu-connection
    if ($LASTEXITCODE -ne 0) { throw 'Could not activate the new pairing.' }
    Write-Output 'Pairing saved. Start capture on the phone.'
} finally {
    Remove-Variable pairing
    $secret.Dispose()
}
