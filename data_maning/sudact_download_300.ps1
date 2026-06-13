$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$BaseUrl = "https://sudact.ru"
$ListUrl = "https://sudact.ru/practice/po-vosstanovleniyu-na-rabote/"
$OutputDir = Join-Path $PSScriptRoot "sudact_decisions_300"
$AddCount = 250
$CurrentCount = @(Get-ChildItem -LiteralPath $OutputDir -Filter "*.docx" -File -ErrorAction SilentlyContinue | Where-Object { $_.Length -gt 1000 }).Count
$TargetCount = $CurrentCount + $AddCount
$LinkReserve = 100
$MaxPages = 999
$DelayMin = 1.5
$DelayMax = 4.0
$LongPauseEvery = 20
$LongPauseMin = 10
$LongPauseMax = 20

New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null

$Headers = @{
    "User-Agent" = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    "Accept-Language" = "ru-RU,ru;q=0.9,en-US;q=0.8,en;q=0.7"
    "Accept" = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
    "Referer" = "https://sudact.ru/"
    "DNT" = "1"
}

$Script:RequestCount = 0

function Start-SmartDelay {
    param([switch]$ForceLong)
    $Script:RequestCount += 1
    if ($ForceLong -or ($Script:RequestCount % $LongPauseEvery -eq 0)) {
        $delay = Get-Random -Minimum ($LongPauseMin * 1000) -Maximum ($LongPauseMax * 1000)
    } else {
        $delay = Get-Random -Minimum ($DelayMin * 1000) -Maximum ($DelayMax * 1000)
    }
    Start-Sleep -Milliseconds ([int]$delay)
}

function ConvertTo-SafeFileName {
    param([string]$Value)
    $name = $Value -replace '[\\/*?:"<>|`r`n`t]+', '_' -replace '\s+', ' '
    $name = $name.Trim(". ")
    if ($name.Length -gt 140) { $name = $name.Substring(0, 140) }
    if ([string]::IsNullOrWhiteSpace($name)) { return "reshenie" }
    return $name
}

function ConvertTo-SaveUrl {
    param([string]$DocUrl)
    return ($DocUrl -replace '/doc/([^/]+)/?$', '/doc/save/$1/')
}

function Get-PageText {
    param([string]$Url)
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        try {
            $response = Invoke-WebRequest -Uri $Url -Headers $Headers -UseBasicParsing -TimeoutSec 45
            return $response.Content
        } catch {
            $wait = 5 * $attempt
            if ($_.Exception.Response -and [int]$_.Exception.Response.StatusCode -eq 429) {
                $wait = Get-Random -Minimum 70 -Maximum 100
            }
            Write-Host "    Request error, attempt $attempt/4: $($_.Exception.Message). Waiting ${wait}s"
            Start-Sleep -Seconds $wait
        }
    }
    return $null
}

function Get-DocLinksFromHtml {
    param([string]$Html)
    $items = New-Object System.Collections.Generic.List[object]
    $seen = @{}
    $pattern = '<a\b[^>]*href=["''](?<href>/(?:regular|arbitral|vsrf|magistrate)/doc/(?!save/)[^/"'']+/?)["''][^>]*>(?<text>.*?)</a>'
    foreach ($match in [regex]::Matches($Html, $pattern, [System.Text.RegularExpressions.RegexOptions]::Singleline)) {
        $href = $match.Groups["href"].Value
        $url = "$BaseUrl$href"
        if ($seen.ContainsKey($url)) { continue }
        $seen[$url] = $true
        $text = $match.Groups["text"].Value -replace '<[^>]+>', ' ' -replace '\s+', ' '
        $text = [System.Net.WebUtility]::HtmlDecode($text).Trim()
        if ([string]::IsNullOrWhiteSpace($text)) { $text = $url }
        $items.Add([pscustomobject]@{ title = $text; url = $url })
    }
    return $items
}

function Get-ExistingDocxCount {
    return @(Get-ChildItem -LiteralPath $OutputDir -Filter "*.docx" -File | Where-Object { $_.Length -gt 1000 }).Count
}

function Save-LinksJson {
    param([object[]]$Links)
    $path = Join-Path $OutputDir "_spisok_ssylok.json"
    $Links | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $path -Encoding UTF8
}

Write-Host "Output dir: $OutputDir"
Write-Host "Target: $TargetCount decisions"

$linksPath = Join-Path $OutputDir "_spisok_ssylok.json"
$allLinks = New-Object System.Collections.Generic.List[object]
$seenUrls = @{}

if (Test-Path -LiteralPath $linksPath) {
    $loaded = Get-Content -LiteralPath $linksPath -Raw -Encoding UTF8 | ConvertFrom-Json
    foreach ($item in @($loaded)) {
        $allLinks.Add($item)
        $seenUrls[$item.url] = $true
    }
    Write-Host "Loaded existing link list: $($allLinks.Count)"
}

$pageNum = [Math]::Max(1, [int][Math]::Floor($allLinks.Count / 10) + 1)
$desiredLinks = $TargetCount + $LinkReserve
while ($allLinks.Count -lt $desiredLinks -and $pageNum -le $MaxPages) {
    $url = if ($pageNum -eq 1) { $ListUrl } else { "$ListUrl`?page=$pageNum" }
    Write-Host "Page ${pageNum}: $url"
    $html = Get-PageText -Url $url
    if (-not $html) {
        Write-Host "  Could not load page, collection stopped."
        break
    }
    $pageLinks = Get-DocLinksFromHtml -Html $html
    $added = 0
    foreach ($item in $pageLinks) {
        if ($allLinks.Count -ge $desiredLinks) { break }
        if ($seenUrls.ContainsKey($item.url)) { continue }
        $seenUrls[$item.url] = $true
        $allLinks.Add($item)
        $added += 1
    }
    if ($added -eq 0) {
        Write-Host "  No new links, catalog ended."
        break
    }
    Save-LinksJson -Links $allLinks.ToArray()
    Write-Host "  Added: $added | Total links: $($allLinks.Count)"
    $pageNum += 1
    Start-SmartDelay
}

$ok = 0
$skip = 0
$fail = 0
for ($i = 0; $i -lt $allLinks.Count; $i++) {
    if ((Get-ExistingDocxCount) -ge $TargetCount) { break }
    $item = $allLinks[$i]
    $num = $i + 1
    $filename = "$(('{0:d4}' -f $num))_$(ConvertTo-SafeFileName $item.title).docx"
    $path = Join-Path $OutputDir $filename
    if ((Test-Path -LiteralPath $path) -and ((Get-Item -LiteralPath $path).Length -gt 1000)) {
        Write-Host ("[{0,4}] Exists: {1}" -f $num, $filename)
        $skip += 1
        continue
    }
    $saveUrl = ConvertTo-SaveUrl $item.url
    Write-Host ("[{0,4}] Downloading: {1}" -f $num, $filename)
    $downloaded = $false
    for ($attempt = 1; $attempt -le 4; $attempt++) {
        try {
            Invoke-WebRequest -Uri $saveUrl -Headers $Headers -OutFile $path -TimeoutSec 90
            if ((Get-Item -LiteralPath $path).Length -le 1000) {
                Remove-Item -LiteralPath $path -Force
                throw "File is too small"
            }
            Write-Host ("       OK: {0:N0} KB" -f ((Get-Item -LiteralPath $path).Length / 1024))
            $ok += 1
            $downloaded = $true
            break
        } catch {
            if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path -Force }
            if ($attempt -lt 4) {
                $wait = 5 * $attempt
                Write-Host "       Attempt $attempt failed: $($_.Exception.Message). Waiting ${wait}s"
                Start-Sleep -Seconds $wait
            } else {
                Write-Host "       Error: $($_.Exception.Message)"
            }
        }
    }
    if (-not $downloaded) {
        $fail += 1
    }
    Start-SmartDelay
}

$files = @(Get-ChildItem -LiteralPath $OutputDir -Filter "*.docx" -File | Where-Object { $_.Length -gt 1000 })
$totalMb = (($files | Measure-Object Length -Sum).Sum / 1MB)
$report = [pscustomobject]@{
    finished_at = (Get-Date).ToString("yyyy-MM-dd HH:mm:ss")
    target_count = $TargetCount
    docx_files = $files.Count
    downloaded_now = $ok
    skipped_existing = $skip
    failed_now = $fail
    total_mb = [Math]::Round($totalMb, 2)
    output_dir = (Resolve-Path -LiteralPath $OutputDir).Path
}
$report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $OutputDir "_report.json") -Encoding UTF8
$report | ConvertTo-Json -Depth 4
