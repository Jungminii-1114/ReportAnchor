<#
.SYNOPSIS
    ReportAnchor 통합 로컬 웹앱 원클릭 실행기 (Windows PowerShell 5.1 / PowerShell 7 호환)

.DESCRIPTION
    Windows 탐색기에서 리포 루트의 `start-reportanchor.bat`을 더블클릭하거나,
    터미널에서 `.\prototype\start-local.ps1`로 바로 실행할 수 있습니다.
    1. 리포 루트 `.env`가 있으면 미설정 환경 변수를 자동 로드합니다(키는 출력하지 않음).
       표·그림 추출은 REPORTANCHOR_PDF_EXTRACTOR=table-figure와 Docling이 설치된 REPORTANCHOR_VLM_PYTHON으로 설정합니다.
    2. 기본 포트(8765)에 이미 ReportAnchor가 실행 중이면 브라우저만 열고 종료합니다.
       다른 프로그램이 포트를 점유 중이면 8766~8775 중 빈 포트를 자동으로 선택합니다.
    3. 필요 시(최초 실행 / UI 소스 변경 / -RebuildFrontend) React 프론트엔드를 자동 빌드합니다.
    4. 루트 Python 3.13 `.venv`가 없거나 패키지가 누락되면 `uv sync --locked --python 3.13`로 자동 구성합니다.
    5. 서버 준비가 완료되면 브라우저를 자동으로 엽니다(종료: Ctrl+C).

.EXAMPLE
    .\start-reportanchor.bat
    .\prototype\start-local.ps1 -NoBrowser
    .\prototype\start-local.ps1 -Port 8800 -RebuildFrontend
    .\prototype\start-local.ps1 -CreateShortcut
#>
[CmdletBinding()]
param(
    [int]$Port = 8765,
    [switch]$NoBrowser,
    [switch]$RebuildFrontend,
    [switch]$CreateShortcut,
    [switch]$PauseOnError
)

$ErrorActionPreference = 'Stop'
try {
    [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
} catch { }

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path   # prototype/
$RepoRoot = Split-Path -Parent $Root                       # repo root
$Frontend = Join-Path $Root 'frontend'                     # prototype/frontend
$Backend = Join-Path $Root 'backend'                       # prototype/backend
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$BatPath = Join-Path $RepoRoot 'start-reportanchor.bat'

function Write-Step {
    param([string]$Tag, [string]$Message)
    Write-Host "[$Tag] $Message" -ForegroundColor Cyan
}

function Test-ReportAnchorHealth {
    param([string]$Target)
    try {
        $health = Invoke-RestMethod -Uri $Target -TimeoutSec 2 -ErrorAction Stop
        return ($health.ok -eq $true)
    } catch {
        return $false
    }
}

function Test-PortInUse {
    param([int]$CheckPort)
    $client = $null
    try {
        $client = New-Object System.Net.Sockets.TcpClient
        $iar = $client.BeginConnect('127.0.0.1', $CheckPort, $null, $null)
        $connected = $iar.AsyncWaitHandle.WaitOne(200)
        if ($connected -and $client.Connected) {
            $client.EndConnect($iar)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        if ($client) { $client.Dispose() }
    }
}

function Import-DotEnvFile {
    param([string]$EnvPath)
    if (-not (Test-Path $EnvPath)) { return 0 }
    $loaded = 0
    foreach ($rawLine in Get-Content -Path $EnvPath -Encoding UTF8) {
        $line = $rawLine.Trim()
        if (-not $line -or $line.StartsWith('#')) { continue }
        $idx = $line.IndexOf('=')
        if ($idx -lt 1) { continue }
        $key = $line.Substring(0, $idx).Trim()
        $val = $line.Substring($idx + 1).Trim()
        if (($val.StartsWith('"') -and $val.EndsWith('"')) -or ($val.StartsWith("'") -and $val.EndsWith("'"))) {
            if ($val.Length -ge 2) { $val = $val.Substring(1, $val.Length - 2) }
        }
        if ($key -and -not [Environment]::GetEnvironmentVariable($key, 'Process')) {
            [Environment]::SetEnvironmentVariable($key, $val, 'Process')
            $loaded++
        }
    }
    return $loaded
}

function Invoke-Checked {
    param([string]$Step, [scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Step 단계가 실패했습니다 (종료 코드 $LASTEXITCODE)."
    }
}

function Test-FrontendNeedsBuild {
    param([string]$FrontendDir, [switch]$ForceRebuild)
    $indexHtml = Join-Path $FrontendDir 'dist\index.html'
    if ($ForceRebuild -or -not (Test-Path $indexHtml)) { return $true }
    $srcDir = Join-Path $FrontendDir 'src'
    if (-not (Test-Path $srcDir)) { return $false }
    $distTime = (Get-Item $indexHtml).LastWriteTimeUtc
    $newer = Get-ChildItem -Path $srcDir -Recurse -File -ErrorAction SilentlyContinue |
        Where-Object { $_.LastWriteTimeUtc -gt $distTime } |
        Select-Object -First 1
    return ($null -ne $newer)
}

function Test-VenvReady {
    param([string]$PythonExe)
    if (-not (Test-Path $PythonExe)) { return $false }
    try {
        & $PythonExe -c "import sys, fastapi, uvicorn, pymupdf, kiwipiepy, langgraph, keyring; assert sys.version_info >= (3, 13)" *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function New-DesktopShortcut {
    param([string]$TargetBat, [string]$WorkDir)
    $desktop = [Environment]::GetFolderPath('Desktop')
    $lnkPath = Join-Path $desktop 'ReportAnchor.lnk'
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($lnkPath)
    $shortcut.TargetPath = $TargetBat
    $shortcut.WorkingDirectory = $WorkDir
    $shortcut.Description = 'ReportAnchor 로컬 AI 보고서 검토 웹앱 실행'
    $shortcut.IconLocation = "$env:SystemRoot\System32\SHELL32.dll,220"
    $shortcut.Save()
    Write-Host "바탕화면 바로가기를 만들었습니다: $lnkPath" -ForegroundColor Green
}

$Opener = $null
$PreviousPort = $env:REPORTANCHOR_PORT

try {
    Write-Host ''
    Write-Host '======================================================' -ForegroundColor DarkCyan
    Write-Host '  ReportAnchor 로컬 AI 보고서 검토 웹앱 (원클릭 실행)' -ForegroundColor White
    Write-Host '======================================================' -ForegroundColor DarkCyan

    if ($CreateShortcut) {
        if (-not (Test-Path $BatPath)) {
            throw "루트 실행 파일(start-reportanchor.bat)을 찾을 수 없습니다: $BatPath"
        }
        New-DesktopShortcut -TargetBat $BatPath -WorkDir $RepoRoot
        exit 0
    }

    # 1. 선택 .env 자동 로드 및 포트 결정
    $envCount = Import-DotEnvFile (Join-Path $RepoRoot '.env')
    if ($envCount -gt 0) {
        Write-Step '1/4' ".env 파일에서 환경 설정 ${envCount}건을 불러왔습니다."
    } else {
        Write-Step '1/4' '실행 환경과 포트를 확인합니다...'
    }

    if (-not $PSBoundParameters.ContainsKey('Port') -and $env:REPORTANCHOR_PORT) {
        $parsedPort = 0
        if ([int]::TryParse($env:REPORTANCHOR_PORT, [ref]$parsedPort) -and $parsedPort -ge 1024 -and $parsedPort -le 65535) {
            $Port = $parsedPort
        }
    }

    $Url = "http://127.0.0.1:$Port"
    $HealthUrl = "$Url/api/health"

    if (Test-ReportAnchorHealth $HealthUrl) {
        Write-Host "ReportAnchor가 이미 실행 중입니다: $Url" -ForegroundColor Green
        if (-not $NoBrowser) { Start-Process $Url }
        exit 0
    }

    if (Test-PortInUse $Port) {
        $originalPort = $Port
        $found = $false
        for ($candidate = $Port + 1; $candidate -le ($Port + 10); $candidate++) {
            $candHealth = "http://127.0.0.1:$candidate/api/health"
            if (Test-ReportAnchorHealth $candHealth) {
                Write-Host "ReportAnchor가 포트 $candidate 에서 이미 실행 중입니다: http://127.0.0.1:$candidate" -ForegroundColor Green
                if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$candidate" }
                exit 0
            }
            if (-not (Test-PortInUse $candidate)) {
                $Port = $candidate
                $found = $true
                break
            }
        }
        if (-not $found) {
            throw "포트 $originalPort~$($originalPort + 10)이 모두 사용 중입니다. -Port 옵션으로 다른 포트를 지정해 주세요."
        }
        $Url = "http://127.0.0.1:$Port"
        $HealthUrl = "$Url/api/health"
        Write-Host "  (안내) 포트 $originalPort 을 다른 프로그램이 사용 중이어서 포트 $Port 로 자동 전환합니다." -ForegroundColor Yellow
    }

    # 2. 프론트엔드 빌드 확인
    $IndexHtml = Join-Path $Frontend 'dist\index.html'
    $needsBuild = Test-FrontendNeedsBuild -FrontendDir $Frontend -ForceRebuild:$RebuildFrontend
    if ($needsBuild) {
        $hasNpm = $null -ne (Get-Command npm -ErrorAction SilentlyContinue)
        if (-not $hasNpm) {
            if (Test-Path $IndexHtml -and -not $RebuildFrontend) {
                Write-Step '2/4' 'npm이 없어 기존 빌드된 UI(dist)를 그대로 사용합니다.'
            } else {
                throw "Node.js(npm)를 찾을 수 없습니다. https://nodejs.org 에서 LTS 버전을 설치한 뒤 다시 실행해 주세요."
            }
        } else {
            Write-Step '2/4' '웹 화면(React)을 빌드합니다...'
            Push-Location $Frontend
            try {
                if (-not (Test-Path (Join-Path $Frontend 'node_modules'))) {
                    Write-Host '  프론트엔드 패키지를 설치합니다 (npm ci)...'
                    Invoke-Checked 'npm ci' { npm ci --no-audit --no-fund }
                }
                Invoke-Checked 'npm run build' { npm run build }
            } finally {
                Pop-Location
            }
        }
    } else {
        Write-Step '2/4' '웹 화면(dist)이 최신 상태입니다.'
    }

    # 3. 루트 Python 3.13 가상환경 (uv)
    if (-not (Test-VenvReady $Python)) {
        if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
            throw @"
uv를 찾을 수 없습니다. 아래 명령으로 uv를 설치한 뒤 다시 실행해 주세요:
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
"@
        }
        Write-Step '3/4' '루트 Python 3.13 가상환경을 구성합니다 (uv sync --locked)...'
        Push-Location $RepoRoot
        $PreviousLinkMode = $env:UV_LINK_MODE
        $env:UV_LINK_MODE = 'copy'
        try {
            Invoke-Checked 'uv sync --locked' { uv sync --locked --python 3.13 }
        } finally {
            $env:UV_LINK_MODE = $PreviousLinkMode
            Pop-Location
        }
    } else {
        Write-Step '3/4' 'Python 3.13 가상환경(.venv) 준비 완료.'
    }

    # 4. 서버 준비 시 브라우저 자동 열기 + 데몬 실행
    Write-Step '4/4' "로컬 웹 서버를 시작합니다: $Url"
    Write-Host '  • 종료하려면 이 창에서 Ctrl+C 를 누르거나 창을 닫으세요.' -ForegroundColor Gray
    Write-Host '  • 브라우저가 열리지 않으면 위 주소를 직접 복사해 접속하세요.' -ForegroundColor Gray
    Write-Host ''

    if (-not $NoBrowser) {
        $Opener = Start-Job -ArgumentList $HealthUrl, $Url -ScriptBlock {
            param($Health, $Target)
            for ($i = 0; $i -lt 160; $i++) {
                try {
                    $h = Invoke-RestMethod -Uri $Health -TimeoutSec 2 -ErrorAction Stop
                    if ($h.ok -eq $true) { Start-Process $Target; return }
                } catch { }
                Start-Sleep -Milliseconds 250
            }
        }
    }

    $env:REPORTANCHOR_PORT = [string]$Port
    Push-Location $Backend
    try {
        & $Python -m reportanchor
        if ($LASTEXITCODE -ne 0) {
            throw "서버가 비정상 종료되었습니다 (종료 코드 $LASTEXITCODE)."
        }
    } finally {
        Pop-Location
    }
} catch {
    Write-Host ''
    Write-Host "[실행 오류] $($_.Exception.Message)" -ForegroundColor Red
    if ($PauseOnError) {
        Write-Host ''
        Read-Host '계속하려면 Enter 키를 누르세요' | Out-Null
    }
    exit 1
} finally {
    $env:REPORTANCHOR_PORT = $PreviousPort
    if ($Opener) { Remove-Job -Job $Opener -Force -ErrorAction SilentlyContinue }
}
