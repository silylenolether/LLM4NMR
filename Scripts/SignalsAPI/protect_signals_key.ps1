# Encrypt a supplied key for this Windows account. Never print its contents.
param([string]$Source = (Join-Path $PSScriptRoot 'APIKey.txt'), [switch]$Replace)
$ErrorActionPreference = 'Stop'
$secretDirectory = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '.secrets'))
$destination = Join-Path $secretDirectory 'signals-api-key.dpapi'
if ((Test-Path -LiteralPath $destination) -and !$Replace) { throw 'Encrypted key already exists; use -Replace to rotate it.' }
$plain = (Get-Content -LiteralPath $Source -Raw).Trim()
if (!$plain -or $plain -match '\s') { throw 'Expected a file containing only the API key.' }
New-Item -ItemType Directory -Path $secretDirectory -Force | Out-Null
$sid = [Security.Principal.WindowsIdentity]::GetCurrent().User
$existingAcl = Get-Acl -LiteralPath $secretDirectory
$rules = @($existingAcl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier]))
$alreadyRestricted = $existingAcl.AreAccessRulesProtected -and $rules.Count -eq 1 -and
    $rules[0].IdentityReference -eq $sid -and $rules[0].AccessControlType -eq 'Allow' -and
    $rules[0].FileSystemRights -eq 'FullControl' -and !$rules[0].IsInherited
if (!$alreadyRestricted) {
    $acl = New-Object Security.AccessControl.DirectorySecurity
    $acl.SetAccessRuleProtection($true, $false)
    $acl.SetOwner($sid)
    $rule = New-Object Security.AccessControl.FileSystemAccessRule($sid, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow')
    $acl.AddAccessRule($rule)
    Set-Acl -LiteralPath $secretDirectory -AclObject $acl
}
$secure = ConvertTo-SecureString $plain -AsPlainText -Force
$encrypted = ConvertFrom-SecureString $secure
$temporary = Join-Path $secretDirectory ('signals-api-key.' + [guid]::NewGuid().ToString('N') + '.tmp')
[IO.File]::WriteAllText($temporary, $encrypted)
$checkSecure = Get-Content -LiteralPath $temporary -Raw | ConvertTo-SecureString
$checkPlain = [Net.NetworkCredential]::new('', $checkSecure).Password
if ($checkPlain -cne $plain) { throw 'Encryption verification failed; original key retained.' }
if (Test-Path -LiteralPath $destination) {
    $backup = Join-Path $secretDirectory ('signals-api-key.' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffffffZ') + '.previous.dpapi')
    [IO.File]::Replace($temporary, $destination, $backup)
} else {
    Move-Item -LiteralPath $temporary -Destination $destination
}
Remove-Item -LiteralPath $Source
$plain = $null
$checkPlain = $null
Write-Output 'Encrypted key verified; plaintext source removed. Key values were not logged.'
