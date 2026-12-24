param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('01_data_profile.py', '02_clean_data.py', '03_spark_sql_eda.py', '04_customer_clustering_and_models.py', '05_gbt_and_spark_scaling.py')]
    [string]$ScriptName
)

$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$driveLetter = @('S', 'R', 'Q', 'P', 'O', 'N', 'M') |
    Where-Object { $null -eq (Get-PSDrive -Name $_ -ErrorAction SilentlyContinue) } |
    Select-Object -First 1

if (-not $driveLetter) {
    throw 'No free drive letter is available for the temporary short-path mapping.'
}

$driveSpec = $driveLetter + ':'
$aliasRoot = $driveSpec + '\'
& subst $driveSpec $projectRoot
if ($LASTEXITCODE -ne 0) {
    throw "Could not create the temporary project path mapping ($driveSpec)."
}

try {
    $tempPath = Join-Path $aliasRoot 'tmp'
    New-Item -ItemType Directory -Force -Path $tempPath | Out-Null

    $env:TEMP = $tempPath
    $env:TMP = $tempPath
    $env:JAVA_HOME = Join-Path $aliasRoot 'tools\jdk-17.0.21.1+2-jre'
    $env:Path = (Join-Path $env:JAVA_HOME 'bin') + ';' + $env:Path

    $python = Join-Path $aliasRoot '.venv\Scripts\python.exe'
    $env:PYSPARK_PYTHON = $python
    $env:PYSPARK_DRIVER_PYTHON = $python
    $script = Join-Path $aliasRoot (Join-Path 'scripts' $ScriptName)
    & $python $script
    if ($LASTEXITCODE -ne 0) {
        throw "The PySpark script exited with code $LASTEXITCODE."
    }
}
finally {
    & subst $driveSpec /D
}
