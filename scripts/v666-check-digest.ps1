param(
    [Parameter(Mandatory = $true)][string]$JsonPath,
    [Parameter(Mandatory = $true)][string]$Semantic,
    [Parameter(Mandatory = $true)][string]$ModelId
)
$ErrorActionPreference = 'Stop'
$d = Get-Content $JsonPath -Raw | ConvertFrom-Json
$params = [int64]$d.param_count
$semOk = $d.semantic_weights_digest -eq $Semantic
$idOk = ($d.model_id_recorded -eq $ModelId) -and ($d.model_id_file_sha256 -eq $ModelId)
if (-not $semOk -or -not $idOk -or $params -ne 15154632) {
    Write-Output "STOP digest semantic=$($d.semantic_weights_digest) params=$params id=$($d.model_id_recorded)"
    exit 1
}
Write-Output "OK params=$params semantic=$($d.semantic_weights_digest.Substring(0, 16))"
exit 0
