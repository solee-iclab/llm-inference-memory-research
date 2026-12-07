param([Parameter(Mandatory=$true)][int]$TargetProcess,[Parameter(Mandatory=$true)][string]$OutputFile)
$ErrorActionPreference='Stop'
$encoding=[System.Text.UTF8Encoding]::new($false)
$writer=[System.IO.StreamWriter]::new($OutputFile,$true,$encoding)
$writer.AutoFlush=$true
Write-Output ('WDDM monitor started for target PID '+$TargetProcess)
$writer.WriteLine(([ordered]@{epoch_s=([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()/1000.0);pid=$TargetProcess;status='monitor_started'} | ConvertTo-Json -Compress))
try {
    while (Get-Process -Id $TargetProcess -ErrorAction SilentlyContinue) {
        $begin=([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()/1000.0)
        try {
            $items=@(Get-CimInstance -ClassName Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory -ErrorAction Stop | Where-Object {$_.Name -like "pid_${TargetProcess}_*"})
            $rows=@($items | ForEach-Object { [ordered]@{name=$_.Name; dedicated_bytes=[uint64]$_.DedicatedUsage; shared_bytes=[uint64]$_.SharedUsage; total_committed_bytes=[uint64]$_.TotalCommitted} })
            $data=[ordered]@{epoch_s=$begin; completed_epoch_s=([DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds()/1000.0); pid=$TargetProcess; instances=$rows; status='ok'}
            if ($rows.Count -gt 0) {
                $data['dedicated_bytes']=[uint64](($rows | ForEach-Object { $_.dedicated_bytes } | Measure-Object -Sum).Sum)
                $data['shared_bytes']=[uint64](($rows | ForEach-Object { $_.shared_bytes } | Measure-Object -Sum).Sum)
            } else { $data['status']='no_matching_instance' }
            $writer.WriteLine(($data | ConvertTo-Json -Compress -Depth 5))
        } catch {
            $writer.WriteLine(([ordered]@{epoch_s=$begin;pid=$TargetProcess;status='counter_error';error=$_.Exception.Message} | ConvertTo-Json -Compress))
            Write-Output ('GPU process counter unavailable: '+$_.Exception.Message)
            break
        }
        Start-Sleep -Milliseconds 1000
    }
} finally { $writer.Dispose() }
