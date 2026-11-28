param(
    [Parameter(Mandatory = $true)][int]$ParentPid
)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System.Runtime.InteropServices;
public static class Awake {
  [DllImport("kernel32.dll")]
  public static extern uint SetThreadExecutionState(uint f);
}
'@
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED.
# A bare 0x80000041 is a signed int in Windows PowerShell and will not cast to UInt32.
$hold = [uint32]2147483713
$clear = [uint32]2147483648
[Awake]::SetThreadExecutionState($hold) | Out-Null
try {
    Wait-Process -Id $ParentPid
} finally {
    [Awake]::SetThreadExecutionState($clear) | Out-Null
}
