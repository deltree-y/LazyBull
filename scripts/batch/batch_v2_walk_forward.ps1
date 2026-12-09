param(
    [ValidatePattern('^[0-9]{8}$')][string]$FinalDate = '20261031',
    [ValidateRange(1, 100)][int]$SplitCount = 3,
    [ValidateRange(1, 120)][int]$TestWindowMonths = 6,
    [string]$BatchId = "value_$FinalDate"+"_wf3",
    [ValidateRange(1, [int]::MaxValue)][int]$InitialCapital = 1000000,
    [switch]$PlanOnly
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$arguments = @('-B', '-u', '-X', 'utf8', '-m', 'scripts.walk_forward', '--engine', 'v2',
    '--final-date', $FinalDate, '--split-count', $SplitCount,
    '--test-window-months', $TestWindowMonths, '--batch-id', $BatchId,
    '--initial-capital', $InitialCapital)
if ($PlanOnly) { $arguments += '--plan-only' }
Push-Location -LiteralPath $projectRoot
try {
    & python @arguments
    $result = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $result
