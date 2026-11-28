param(
    [Parameter(Mandatory = $true)][string]$RunDir
)
$ErrorActionPreference = 'Stop'
$pj = Join-Path $RunDir 'report\pilot.json'
if (-not (Test-Path $pj)) {
    Write-Output "STOP missing $pj"
    exit 2
}
$j = Get-Content $pj -Raw | ConvertFrom-Json
if ($j.status -ne 'completed') {
    Write-Output "STOP status=$($j.status)"
    exit 2
}
$n = @($j.cycles).Count
if ($n -ne 6) {
    Write-Output "STOP cycles=$n"
    exit 2
}
$peak = 0L
$samples = 0L
foreach ($c in $j.cycles) {
    if ($c.max_updates_cap_bound) {
        Write-Output "STOP update cap bound at cycle $($c.cycle)"
        exit 4
    }
    if ($null -eq $c.train) {
        Write-Output "STOP no train report at cycle $($c.cycle)"
        exit 5
    }
    $err = [int64]$c.selfplay.inference.errors
    if ($err -ne 0) {
        Write-Output "STOP inference errors=$err at cycle $($c.cycle)"
        exit 5
    }
    foreach ($m in @($c.train.metrics)) {
        foreach ($name in @('total_loss', 'policy_loss', 'wdl_loss', 'grad_norm')) {
            $v = [double]$m.$name
            # Windows PowerShell 5.1 has IsNaN and IsInfinity, not IsFinite.
            if ([double]::IsNaN($v) -or [double]::IsInfinity($v)) {
                Write-Output "STOP non-finite $name at cycle $($c.cycle)"
                exit 5
            }
        }
    }
    foreach ($phase in @('collect', 'train', 'eval')) {
        $g = $c.gpu.$phase
        if ($null -ne $g -and $null -ne $g.peak_vram_mb) {
            $samples += [int64]$g.samples
            $p = [int64]$g.peak_vram_mb
            if ($p -gt $peak) { $peak = $p }
        }
    }
}
if ($samples -lt 1) {
    Write-Output "STOP no VRAM samples"
    exit 3
}
if ($peak -gt 3072) {
    Write-Output "STOP peak_vram_mb=$peak"
    exit 3
}
Write-Output "OK cycles=6 peak_vram_mb=$peak samples=$samples"
exit 0
