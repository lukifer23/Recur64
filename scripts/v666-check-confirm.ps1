param(
    [Parameter(Mandatory = $true)][string]$JsonPath
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path $JsonPath)) {
    Write-Output "STOP missing $JsonPath"
    exit 2
}
$j = Get-Content $JsonPath -Raw | ConvertFrom-Json
$leaves = [int]$j.arena.leaves_in_flight
$sims = [int]$j.arena.simulations
$games = [int]$j.arena.games
$refR = [int]$j.arena.reference_recurrence
$candR = [int]$j.arena.candidate_recurrence
$peak = 0L
if ($null -ne $j.gpu.peak_vram_mb) { $peak = [int64]$j.gpu.peak_vram_mb }
$samples = 0L
if ($null -ne $j.gpu.samples) { $samples = [int64]$j.gpu.samples }
if ($leaves -ne 2 -or $sims -ne 32 -or $games -ne 192 -or $refR -ne 1 -or $candR -ne 4) {
    Write-Output "STOP arena contract leaves=$leaves sims=$sims games=$games refR=$refR candR=$candR"
    exit 2
}
if ($samples -lt 1) {
    Write-Output "STOP confirm has no VRAM samples"
    exit 3
}
if ($peak -gt 3072) {
    Write-Output "STOP confirm peak_vram_mb=$peak"
    exit 3
}
if ([int]$j.inference_errors -ne 0) {
    Write-Output "STOP confirm inference_errors=$($j.inference_errors)"
    exit 5
}
$score = [double]$j.result.adjudicated.score
$lo = [double]$j.result.adjudicated.score_ci_low
$hi = [double]$j.result.adjudicated.score_ci_high
Write-Output "OK adjudicated=$score ci=[$lo, $hi] peak_vram_mb=$peak"
exit 0
