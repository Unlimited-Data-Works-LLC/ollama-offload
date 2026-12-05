#Requires -Version 7.0
<#
.SYNOPSIS
  OllamaOffload.psm1 — PowerShell 7 twin of ollama_offload.py.
  One call surface (Invoke-OllamaCall) for any PowerShell consumer.

.DESCRIPTION
  Five properties this module is responsible for:
    1. Nothing hardcoded  - model, context window, timeouts and limits come from config
                            or from the host at runtime
    2. Dynamic discovery  - /api/ps and /api/show once per process, cached module-scope
    3. Congestion control - exponential backoff, then a persistent per-host cooldown
    4. Structured output  - optional -Schema hashtable, sent as /api/chat's 'format' field
    5. No policy gating   - this module transports; the calling pipeline decides what is
                            allowed to be sent and what may be done with the answer

  It shares state with the Python twin so mixed-language callers never fight each other:
  the same config file, the same cooldown sentinel under $env:TEMP, and the same
  OLLAMA_OFFLOAD_* environment overrides. A cooldown armed by a Python caller is therefore
  honoured by a PowerShell one, which is the point -- a backed-off endpoint should stay
  backed off regardless of which twin noticed.

  Usage:
    Import-Module ./OllamaOffload.psm1 -Force
    $cfg   = Get-OllamaConsumerConfig -Name 'summarizer'
    $bytes = if ($cfg.max_input_bytes_override) { [int]$cfg.max_input_bytes_override }
             else { Get-OllamaContextBytes -Ratio ($cfg.context_usage_ratio ?? 0.40) }
    try {
      $out = Invoke-OllamaCall -TaskPrompt $prompt -Schema $schema
    } catch [OllamaUnavailable] {
      # Degrade gracefully: the host is down or in cooldown. Return an empty payload
      # rather than failing the whole batch.
    }

.NOTES
  PowerShell 7 only: ternary (?:), null-coalescing (??), class-based exceptions and
  Invoke-RestMethod -TimeoutSec.

  Host selection:
    - OLLAMA_OFFLOAD_HOST picks `hosts.<name>` from the config. A name that is NOT in the
      map raises OllamaConfigError rather than falling back, because a typo that silently
      routes back to the default host is indistinguishable from success.
    - OLLAMA_OFFLOAD_URL supplies a raw /api/chat URL, bypassing the map entirely, for a
      one-off host.
    - Get-OllamaActiveHost returns the resolved name, so a caller can record which host
      actually answered.
#>

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

# ---- Custom exception types ------------------------------------------------
# Mirrors the Python exception hierarchy:
#   OllamaCallError  = base for all call-time failures the consumer can recover from
#   OllamaUnavailable = subclass — cheap fast-fail during cooldown or reachability.
# The subclass relationship is a CONTRACT: consumers catch [OllamaCallError] to sweep
# BOTH branches; a bare `System.Exception` parent (previous shape) leaked past that catch.
# Order matters — OllamaCallError MUST be defined before OllamaUnavailable.
class OllamaCallError : System.Exception {
    OllamaCallError([string]$Msg) : base($Msg) {}
}
class OllamaUnavailable : OllamaCallError {
    OllamaUnavailable([string]$Msg) : base($Msg) {}
}
# Twin of Python OllamaPromptTooLarge: the prompt (plus system) exceeds -InputRatio x the num_ctx this call
# would send. Raised BEFORE sending; nothing is cut or sent; no cooldown (the host is fine).
class OllamaPromptTooLarge : OllamaCallError {
    [int]$Chars; [int]$Budget; [double]$Ratio; [int]$ContextTokens; [bool]$ContextConfirmed
    OllamaPromptTooLarge([int]$Chars, [int]$Budget, [double]$Ratio, [int]$ContextTokens, [bool]$ContextConfirmed) : base(
        "prompt too large: $Chars chars > budget $Budget (ratio $Ratio of a $ContextTokens-token window" +
        $(if ($ContextConfirmed) { '' } else { ', the FALLBACK window: no live reading' }) + '); nothing was sent or cut') {
        $this.Chars = $Chars; $this.Budget = $Budget; $this.Ratio = $Ratio
        $this.ContextTokens = $ContextTokens; $this.ContextConfirmed = $ContextConfirmed
    }
}
# Startup-time config error — distinct from OllamaCallError so callers can
# differentiate a misconfiguration (fix env / config) from a call failure
# (retry / cooldown). Raised only when OLLAMA_OFFLOAD_HOST is EXPLICITLY set to a
# name absent from the `hosts` map; Python parity with OllamaConfigError.
class OllamaConfigError : System.Exception {
    OllamaConfigError([string]$Msg) : base($Msg) {}
}

# ---- Paths, module-scope cache ---------------------------------------------
# The module and its config live side by side.
# F5: source of the value _Discover / _DiscoverModelForHost most recently
# returned. Values: 'env', 'ps', 'tags', 'cfg', 'hint', 'unknown'. The call
# path forces a fresh discovery against the per-call base_url when this is
# 'hint', so a REACHABLE host that was never asked does not receive the
# import-time hint's homelab-specific model name. Python parity:
# _DEFAULT_MODEL_SOURCE (module global).
$Script:DefaultModelSource = 'unknown'
# OLLAMA_OFFLOAD_CONFIG relocates the config file, for the case where this module is
# vendored into another tree read-only and the caller's real hosts must live outside
# the dependency. Python parity: _CONFIG_PATH reads the same variable.
$Script:ConfigPath   = if ($env:OLLAMA_OFFLOAD_CONFIG) { $env:OLLAMA_OFFLOAD_CONFIG }
                       else { Join-Path $PSScriptRoot 'ollama_offload_config.json' }
$Script:CooldownPath = Join-Path $env:TEMP 'ollama_offload_cooldown.until'   # SHARED with Python
$Script:Discovered   = $null     # cached { Model, ContextTokens, KeepAlive, BaseUrl }
$Script:CachedConfig = $null
$Script:ActiveHost   = $null     # cached { Name, Url } — resolved once per process
# DA-round4 (B) mirror of 02e04db: serialize the F5 refresh block in
# `_InvokeOllamaCallOnce` so a concurrent reader between the .Model write
# and the .ContextTokens write cannot observe (new_model, old_tokens). The
# block probes context into a LOCAL first (up to ~10s of wall time on the
# /api/ps + /api/show fetch) and then commits BOTH writes under this lock,
# making the observable transition atomic across concurrent writers. Readers
# (`Get-OllamaContextBytes`, the F4 identity guard) stay lock-free — .NET
# single-reference writes are atomic on a 64-bit host and the homelab
# consumer is single-threaded in practice; the lock is defense against a
# future async caller pattern, not a correctness dependency of the hot path.
# Python parity: `_F5_REFRESH_LOCK = threading.Lock()`.
$Script:F5RefreshLock = [System.Threading.SemaphoreSlim]::new(1, 1)

# ---- Config loader (SSOT: ollama_offload_config.json) -----------------------
function Get-OllamaConfig {
    [CmdletBinding()] param()
    if ($Script:CachedConfig) { return $Script:CachedConfig }
    if (-not (Test-Path $Script:ConfigPath)) {
        throw [OllamaCallError]::new("ollama_offload_config.json not found at $($Script:ConfigPath)")
    }
    $Script:CachedConfig = Get-Content -Raw $Script:ConfigPath | ConvertFrom-Json -AsHashtable
    return $Script:CachedConfig
}

function Get-OllamaConsumerConfig {
    [CmdletBinding()] param([Parameter(Mandatory)] [string]$Name)
    # Consumer
    # sections sit at the TOP LEVEL of ollama_offload_config.json (summarizer, classifier,
    # and any others you define). There is NO `consumers`
    # wrapper — a nested lookup silently returns {} for every consumer, which then
    # falls through to hardcoded defaults + defeats config tuning.
    $cfg = Get-OllamaConfig
    return ($cfg[$Name] ?? @{})
}

# ---- Env-override helpers --------------------------------------------------
function _EnvOr {
    param([string]$EnvName, $Default)
    $v = [Environment]::GetEnvironmentVariable($EnvName)
    if ($null -ne $v -and $v -ne '') { return $v }
    return $Default
}

function _ResolveDefaultTemperature {
    <#
    .SYNOPSIS
      Default sampling temperature, mirroring the Python twin's precedence exactly.
    .DESCRIPTION
      Closes a measured parity gap. The two twins were sending
      DISJOINT `options` payloads:

          Python : options = @{ temperature = 0.1 }     <- no num_ctx
          PSM1   : options = @{ num_ctx = <discovered> } <- no temperature

      Each sent what the other omitted, so the same logical call produced a different
      wire body depending on which twin a consumer happened to import. PowerShell
      callers were getting the SERVER default temperature while Python callers got
      0.1 -- silently, with nothing in either module hinting at the difference.

      Precedence is copied from Python `_DEFAULT_TEMPERATURE` and must stay in step:
        OLLAMA_OFFLOAD_TEMPERATURE -> config.temperature -> 0.1
    #>
    $v = _EnvOr 'OLLAMA_OFFLOAD_TEMPERATURE' $null
    if ($null -eq $v -or $v -eq '') {
        $cfg = Get-OllamaConfig
        if ($null -ne $cfg -and $null -ne $cfg.temperature) { $v = $cfg.temperature }
    }
    if ($null -eq $v -or $v -eq '') { return 0.1 }
    return [double]$v
}

function _ResolveActiveHost {
    # Mirrors the Python twin's _resolve_active_host.
    # Precedence:
    #   1. OLLAMA_OFFLOAD_URL env — raw chat URL, bypasses the `hosts` map
    #      (name recorded as '<env-url>' for audit).
    #   2. OLLAMA_OFFLOAD_HOST env — picks `hosts.<name>`. If EXPLICIT + name absent from
    #      the map, raise OllamaConfigError (typo trap).
    #   3. `$cfg.default_host` → `hosts.<default_host>.url`.
    #   4. Implicit fallback to legacy top-level `$cfg.url` (backward compat with
    #      pre-multi-host configs, applied only when env not explicit).
    #   5. Last-resort literal http://localhost:11434/api/chat.
    # Cached module-scope so multiple callers see the same resolved host.
    if ($Script:ActiveHost) { return $Script:ActiveHost }

    $rawUrlEnv = _EnvOr 'OLLAMA_OFFLOAD_URL'   $null
    if (-not $rawUrlEnv) { $rawUrlEnv = _EnvOr 'OLLAMA_OFFLOAD_URL' $null }
    if ($rawUrlEnv) {
        # Python parity: the raw-URL host still carries the config's top-level model pin.
        $Script:ActiveHost = @{ Name = '<env-url>'; Url = $rawUrlEnv; Model = (Get-OllamaConfig)['model'] }
        return $Script:ActiveHost
    }

    $cfg         = Get-OllamaConfig
    $envHost     = _EnvOr 'OLLAMA_OFFLOAD_HOST' $null
    $hostName    = $envHost ?? ($cfg['default_host'] ?? 'primary')
    $hostsMap    = $cfg['hosts'] ?? @{}
    $hostEntry   = $hostsMap[$hostName]

    if ($envHost -and (-not $hostEntry) -and $hostsMap.Count -gt 0) {
        $known = ($hostsMap.Keys | Sort-Object) -join ', '
        if (-not $known) { $known = '<none>' }
        throw [OllamaConfigError]::new(
            "OLLAMA_OFFLOAD_HOST='$envHost' but no such host in " +
            "ollama_offload_config.json:hosts (known: [$known]). Fix: either " +
            "add hosts.$envHost to the config, unset OLLAMA_OFFLOAD_HOST to use " +
            "default_host='$($cfg['default_host'])', or set OLLAMA_OFFLOAD_URL / " +
            "OLLAMA_OFFLOAD_URL for a one-off raw-URL override."
        )
    }
    if (-not $hostEntry) { $hostEntry = @{} }
    $configUrl = $hostEntry['url'] ?? $cfg['url'] ?? 'http://localhost:11434/api/chat'
    # Python parity (_resolve_active_host): the entry's model pin, else the top-level one.
    $Script:ActiveHost = @{ Name = $hostName; Url = $configUrl; Model = ($hostEntry['model'] ?? $cfg['model']) }
    return $Script:ActiveHost
}

function _ResolveHostByName {
    # Twin of Python `_resolve_host_by_name`.
    # Pure lookup — no env precedence, no cache. Unknown name raises OllamaConfigError
    # (typo trap symmetric with _ResolveActiveHost rule 3). Used by Invoke-OllamaCall
    # when -Host <name> is passed to route a single call to a specific configured host.
    param([Parameter(Mandatory)] [string]$Name)
    $cfg      = Get-OllamaConfig
    $hostsMap = $cfg['hosts'] ?? @{}
    $entry    = $hostsMap[$Name]
    if (-not $entry) {
        $known = ($hostsMap.Keys | Sort-Object) -join ', '
        if (-not $known) { $known = '<none>' }
        throw [OllamaConfigError]::new(
            "Invoke-OllamaCall -Host '$Name' but no such host in " +
            "ollama_offload_config.json:hosts (known: [$known]). Fix: add " +
            "hosts.$Name to the config, or omit -Host to use the " +
            "module-resolved active host ('$((_ResolveActiveHost).Name)')."
        )
    }
    return @{
        Name  = $Name
        Url   = $entry['url'] ?? $cfg['url'] ?? 'http://localhost:11434/api/chat'
        # Preserve $null when both entry and cfg OMIT `model` so
        # `_InvokeOllamaCallOnce` falls through to per-host runtime
        # discovery (the discovered value from `_DiscoverModelForHost`).
        # Prior shape `?? <hardcoded name>` shadowed the discovered
        # model on every -HostName call and dropped OLLAMA_OFFLOAD_MODEL
        # precedence. Python parity: _resolve_host_by_name at :246 —
        # `entry.get("model") or _CFG.get("model")` (no hint fallback).
        Model = $entry['model'] ?? $cfg['model']
        ContextTokensFallback = $entry['context_tokens_fallback'] ?? $cfg['context_tokens_fallback'] ?? 8192
    }
}

function Get-OllamaActiveHost {
    <#
    .SYNOPSIS
      Return the currently-resolved active host name — PS twin of Python
      `active_host_name()` (ollama_offload.py L141). Public accessor so PS
      consumers can record which Ollama host served the response in their
      audit output (source-of-truth for `hosts.<name>` selection).
    .OUTPUTS
      [string] the resolved host name. '<env-url>' when OLLAMA_OFFLOAD_URL
      was used to bypass the `hosts` map with a raw chat URL.
    .NOTES
      Throws `OllamaConfigError` if `OLLAMA_OFFLOAD_HOST` names a host absent from
      `ollama_offload_config.json:hosts` (typo trap — see the README
      the README for the precedence
      contract). This is distinct from `OllamaCallError` — consumers using
      `catch [OllamaCallError]` for fail-open MUST add a separate
      `catch [OllamaConfigError]` clause to surface misconfig to the operator.
    #>
    [CmdletBinding()] param()
    return (_ResolveActiveHost).Name
}

function Get-OllamaLoadedModels {
    <#
    .SYNOPSIS
      Names of the models the host has loaded in memory right now (/api/ps). PS twin of Python
      `loaded_models()`. For GPU housekeeping. Throws when the host does not answer: an unknown
      state is never reported as "nothing loaded".
    .PARAMETER BaseUrl
      API root (no /api/...). Defaults to the active host.
    #>
    [CmdletBinding()] param([string]$BaseUrl, [int]$TimeoutSec = 5)
    $base = if ($BaseUrl) { $BaseUrl } else { _GetBaseUrl }
    $ps = Invoke-RestMethod -Method Get -Uri "$base/api/ps" -TimeoutSec $TimeoutSec
    # An entry without a name is skipped, same as the Python twin (it cannot be unloaded by name anyway).
    # Test the property first: under StrictMode reading a missing .name throws.
    return @($ps.models | Where-Object { $_.PSObject.Properties['name'] -and $_.name } | ForEach-Object { $_.name })
}

function Invoke-OllamaUnload {
    <#
    .SYNOPSIS
      Ask the host to drop a model from memory now (/api/generate, keep_alive 0). PS twin of
      Python `unload()`. Ollama answers before its runner has released the VRAM, so a caller that
      needs the memory must wait for it to show as free. Never re-pins.
    #>
    [CmdletBinding()] param([Parameter(Mandatory)][string]$Model, [string]$BaseUrl, [int]$TimeoutSec = 60)
    $base = if ($BaseUrl) { $BaseUrl } else { _GetBaseUrl }
    $body = @{ model = $Model; keep_alive = 0 } | ConvertTo-Json -Compress
    Invoke-RestMethod -Method Post -Uri "$base/api/generate" -Body $body -ContentType 'application/json' -TimeoutSec $TimeoutSec | Out-Null
}

function _GetBaseUrl {
    # LEGACY entry-point retained for internal callers (_Discover, Test-OllamaReachable,
    # Invoke-OllamaCall). Composes _ResolveActiveHost with OLLAMA_OFFLOAD_OLLAMA_BASE_URL BC
    # override + tail-strip so callers get the API root (append /api/ps, /api/show,
    # /api/tags, /api/chat).
    $active    = _ResolveActiveHost
    $configUrl = $active.Url
    $url       = _EnvOr 'OLLAMA_OFFLOAD_OLLAMA_BASE_URL' $configUrl
    # Strip trailing `/api/<endpoint>` so callers get the ROOT and can build endpoints.
    return ($url -replace '/api/[^/]+/?$', '')
}

# ---- P2 — Dynamic discovery (/api/show, cached per process) ----------------
$Script:DiscoverCallCount = 0
function _Discover {
    # Test-scope spy: T20 asserts $Script:DiscoverCallCount == 0 after an
    # Invoke-OllamaCall -HostName path, pinning that per-call HostName skips
    # module discovery (Batch-1 db-sme fold; MF-1 pre-fix bug).
    $Script:DiscoverCallCount++
    if ($Script:Discovered) { return $Script:Discovered }
    $cfg     = Get-OllamaConfig
    $baseUrl = _GetBaseUrl
    $hint    = $cfg['model']                                        # config's preferred model (hint)
    $fallbk  = [int]($cfg['context_tokens_fallback'] ?? 8192)

    # F5: OLLAMA_OFFLOAD_MODEL env override wins at discovery (parity with
    # Python `_discover_model`). Also stamps $Script:DefaultModelSource so
    # the per-call ladder in `_InvokeOllamaCallOnce` can tell where the
    # active-host model came from.
    # c0961a3 (i/v): strip on read so a whitespace-bearing env value
    # ("  qwen3:8b  ") does not ship to Ollama and 404; empty-after-strip
    # falls through as UNSET (truthy check below treats '' as $false).
    $envOverride = _EnvOr 'OLLAMA_OFFLOAD_MODEL' $null
    if ($envOverride) { $envOverride = $envOverride.Trim() }
    $modelName   = $null
    if ($envOverride) {
        $modelName = $envOverride
        $Script:DefaultModelSource = 'env'
    }

    # If no hint, ask /api/ps for currently-loaded models and pick first.
    if (-not $modelName) {
        $modelName = $hint
        if ($modelName) { $Script:DefaultModelSource = 'cfg' }
    }
    if (-not $modelName) {
        $picked = _PickChatModel -BaseUrl $baseUrl
        if ($picked) {
            $modelName = $picked.Name
            $Script:DefaultModelSource = $picked.Source
        }
    }

    if (-not $modelName) {
        # F5: nothing chose a model. Match Python: no guess. Stamp the source so the per-call
        # ladder re-discovers against the resolved per-call base_url, or raises.
        $Script:DefaultModelSource = 'hint'
        $Script:Discovered = @{ Model = $null; ContextTokens = $fallbk; KeepAlive = '5m'; BaseUrl = $baseUrl }
        return $Script:Discovered
    }

    try {
        $show = Invoke-RestMethod -Method Post -Uri "$baseUrl/api/show" `
                    -ContentType 'application/json' `
                    -Body (@{ name = $modelName } | ConvertTo-Json) -TimeoutSec 8
    } catch {
        # /api/show failed — intentionally undersized fallback so a truncated payload
        # surfaces the discovery failure loudly (matches Python behavior).
        $Script:Discovered = @{ Model = $modelName; ContextTokens = $fallbk; KeepAlive = '5m'; BaseUrl = $baseUrl }
        return $Script:Discovered
    }

    # Bug fix: this twin could not complete ANY call against a reasoning model.
    #
    # `/api/show` returns `parameters` as a multi-line STRING, not an object:
    #     temperature   1
    #     top_k        20
    #     ...            (and no num_ctx at all for this model)
    # so `$show.parameters.num_ctx` is a property access ON A STRING. Under
    # `Set-StrictMode -Version Latest` that THROWS PropertyNotFoundException instead of
    # yielding $null, and the exception surfaced at the Invoke-OllamaCall frame, which made
    # it read like a call-path failure rather than a discovery one.
    #
    # The Python twin does the equivalent lookup with .get() and quietly returns None, so
    # the two languages disagreed on the SEMANTICS of a missing key, not on the logic. That
    # is the sharpest form of twin drift: identical code shape, divergent behaviour, and
    # only one side fails loudly.
    # ⭐ PRIMARY SOURCE = /api/ps, NOT model_info. and the bug it replaces
    # was mine from earlier the same day.
    #
    # Ollama exposes TWO context numbers and they are NOT interchangeable:
    #   /api/ps    models[].context_length = the LOADED RUNTIME context (what is actually
    #                                        being served right now)          -> 98304
    #   /api/show  model_info.<arch>.context_length = the ARCHITECTURAL MAX   -> 262144
    #
    # My earlier parse fix took this twin from "throws on every call" to "works but requests
    # the ARCHITECTURAL max", because the params text carries no num_ctx and the code fell
    # straight through to the model_info scan. Requesting 262144 against a model loaded at
    # 98304 forces Ollama to RELOAD 24 GB at 2.67x the KV cache, which spills to CPU — a
    # single call went from ~8.7s to >240s. Worse, the Python twin sends 98304, so the two
    # twins THRASHED the model: every alternation paid a full reload.
    #
    # Python's _discover_context_tokens already documented this ("/api/ps ... is what
    # actually gets served"). I used the source its docstring warns against. Same precedence
    # here now: /api/ps -> params num_ctx -> model_info (architectural, last resort) ->
    # config fallback.
    $ctxTokens = 0
    try {
        $ps = Invoke-RestMethod -Uri "$baseUrl/api/ps" -TimeoutSec 5
        if ($null -ne $ps -and $ps.PSObject.Properties.Name -contains 'models') {
            foreach ($m in $ps.models) {
                if ($m.name -eq $modelName -and $m.PSObject.Properties.Name -contains 'context_length') {
                    $ctxTokens = [int]$m.context_length; break
                }
            }
        }
    } catch { }   # not loaded / probe failed -> fall through to the declared sources below

    $paramText = if ($show.PSObject.Properties.Name -contains 'parameters') { $show.parameters } else { $null }
    if ($paramText -is [string] -and $paramText) {
        $m = [regex]::Match($paramText, '(?m)^\s*num_ctx\s+(\d+)\s*$')
        if ($m.Success) { $ctxTokens = [int]$m.Groups[1].Value }
    }
    elseif ($null -ne $paramText -and $paramText.PSObject.Properties.Name -contains 'num_ctx') {
        $ctxTokens = [int]$paramText.num_ctx      # object form, older Ollama vintages
    }
    if ($ctxTokens -le 0 -and $show.PSObject.Properties.Name -contains 'model_info') {
        # arch key varies; scan for any *.context_length
        foreach ($k in $show.model_info.PSObject.Properties.Name) {
            if ($k -like '*.context_length') { $ctxTokens = [int]$show.model_info.$k; break }
        }
    }
    if ($ctxTokens -le 0) { $ctxTokens = $fallbk }

    # Same String-vs-object trap as num_ctx above — keep_alive lives in the SAME
    # multi-line parameters text, so the object-style access would throw identically.
    $keepAlive = '5m'
    if ($paramText -is [string] -and $paramText) {
        $km = [regex]::Match($paramText, '(?m)^\s*keep_alive\s+(\S+)\s*$')
        if ($km.Success) { $keepAlive = $km.Groups[1].Value }
    }
    elseif ($null -ne $paramText -and $paramText.PSObject.Properties.Name -contains 'keep_alive') {
        $keepAlive = $paramText.keep_alive
    }

    $Script:Discovered = @{ Model = $modelName; ContextTokens = $ctxTokens; KeepAlive = $keepAlive; BaseUrl = $baseUrl }
    return $Script:Discovered
}

# ---- Per-host discovery helpers (F3: base_url threading) -------------------
# Twins of Python `_discover_model(base_url=)` + `_discover_context_tokens(base_url=)`.
# UNCACHED, one probe per call: caching would defeat per-host discovery when
# `-HostName` targets a host that is NOT the module-active one. The active-
# host path continues to use `_Discover` (cached module-scope) — these helpers
# only fire when the ladder in `_InvokeOllamaCallOnce` needs a fresh probe
# against a resolved per-call base_url.
function _CanChat {
    # Twin of Python `_can_chat`: judged by /api/show `capabilities`; the name is consulted only
    # when the host gives no list (older Ollama, or /api/show failed).
    param([Parameter(Mandatory)] [string]$BaseUrl, [Parameter(Mandatory)] [string]$Name)
    try {
        $show = Invoke-RestMethod -Method Post -Uri "$BaseUrl/api/show" `
                    -ContentType 'application/json' `
                    -Body (@{ model = $Name } | ConvertTo-Json) -TimeoutSec 5
        if ($show.PSObject.Properties.Name -contains 'capabilities' -and $show.capabilities) {
            return (@($show.capabilities) -contains 'completion')
        }
    } catch { }
    return ($Name -notmatch 'embed')
}

function _PickChatModel {
    # First loaded model that can chat, in the order the host lists them; else the largest
    # installed one that can. $null when the host offers none.
    param([Parameter(Mandatory)] [string]$BaseUrl)
    foreach ($source in 'ps', 'tags') {
        try {
            $reply = Invoke-RestMethod -Method Get -Uri "$BaseUrl/api/$source" -TimeoutSec 5
            $models = @($reply.models | Where-Object { $_ -and $_.PSObject.Properties.Name -contains 'name' -and $_.name })
            if ($source -eq 'tags') {
                $models = @($models | Sort-Object -Descending -Property `
                    @{ Expression = { if ($_.PSObject.Properties.Name -contains 'size') { [long]$_.size } else { 0 } } }, name)
            }
            foreach ($m in $models) {
                if (_CanChat -BaseUrl $BaseUrl -Name $m.name) { return @{ Name = $m.name; Source = $source } }
            }
        } catch { }
    }
    return $null
}

function _DiscoverModelForHost {
    param([Parameter(Mandatory)] [string]$BaseUrl)
    # Env override wins (parity with `_Discover` above).
    # c0961a3 (i/v): strip on read; empty-after-strip = UNSET.
    $envOverride = _EnvOr 'OLLAMA_OFFLOAD_MODEL' $null
    if ($envOverride) { $envOverride = $envOverride.Trim() }
    if ($envOverride) {
        $Script:DefaultModelSource = 'env'
        return $envOverride
    }
    $picked = _PickChatModel -BaseUrl $BaseUrl
    if ($picked) {
        $Script:DefaultModelSource = $picked.Source
        return $picked.Name
    }
    # Everything failed: only a config pin is left.
    $cfg = Get-OllamaConfig
    $cfgPin = $cfg['model']
    if ($cfgPin) {
        $Script:DefaultModelSource = 'cfg'
        return $cfgPin
    }
    $Script:DefaultModelSource = 'hint'
    return $null
}

function _ProbeContextTokensForHostStrict {
    # DA-round4 (A) mirror of 02e04db: STRICT context probe. Returns the
    # discovered runtime context on success, or $null when the probe would
    # have fallen through to `context_tokens_fallback`. Distinguishes the
    # fallback CONSTANT from a real discovered value that happens to equal
    # it — so the F5 refresh at :~776 can SKIP the write instead of
    # clobbering a possibly-more-accurate import-time cached ContextTokens
    # with the fallback (an identity-match on the constant would false-
    # positive whenever /api/ps genuinely reports 8192 as the loaded
    # num_ctx). `_DiscoverContextTokensForHost` wraps this and applies the
    # fallback for callers that still want an int. Python parity:
    # `_probe_context_tokens_strict`.
    param(
        [Parameter(Mandatory)] [string]$Model,
        [Parameter(Mandatory)] [string]$BaseUrl
    )

    # Env override.
    $envCtx = _EnvOr 'OLLAMA_OFFLOAD_CONTEXT_TOKENS' $null
    if ($envCtx) {
        try { return [int]$envCtx } catch { }
    }

    # PRIMARY: /api/ps — the LOADED runtime context (what actually gets served).
    try {
        $ps = Invoke-RestMethod -Method Get -Uri "$BaseUrl/api/ps" -TimeoutSec 5
        if ($null -ne $ps -and $ps.PSObject.Properties.Name -contains 'models') {
            foreach ($m in $ps.models) {
                $mk = _ModelKey $Model
                $names = @()
                if ($m.PSObject.Properties.Name -contains 'name')  { $names += (_ModelKey $m.name) }
                if ($m.PSObject.Properties.Name -contains 'model') { $names += (_ModelKey $m.model) }
                if (($names -contains $mk) -and
                    $m.PSObject.Properties.Name -contains 'context_length') {
                    return [int]$m.context_length
                }
            }
        }
    } catch { }

    # FALLBACK PROBE: /api/show num_ctx from parameters text.
    try {
        $show = Invoke-RestMethod -Method Post -Uri "$BaseUrl/api/show" `
                    -ContentType 'application/json' `
                    -Body (@{ model = $Model } | ConvertTo-Json) -TimeoutSec 5
        $paramText = if ($show.PSObject.Properties.Name -contains 'parameters') { $show.parameters } else { $null }
        if ($paramText -is [string] -and $paramText) {
            $m = [regex]::Match($paramText, '(?m)^\s*num_ctx\s+(\d+)\s*$')
            if ($m.Success) { return [int]$m.Groups[1].Value }
        }
    } catch { }

    return $null
}

function _DiscoverContextTokensForHost {
    # F4: context tokens keyed to (model, base_url) tuple, not `model` alone.
    # A same-model fleet (host A + host B both serving qwen3:8b at different
    # num_ctx) MUST NOT reuse the module-active host's context on the wire
    # to the override host — that is the silent over-fill this fix closes.
    #
    # DA-round4 (A) mirror of 02e04db: wraps `_ProbeContextTokensForHostStrict`
    # and applies `$cfg.context_tokens_fallback` on the strict-$null path.
    # Callers that must DISTINGUISH the fallback constant from a genuine
    # discovered value (the F5 refresh at :~776 does) call the strict form
    # directly. Python parity: `_discover_context_tokens`.
    param(
        [Parameter(Mandatory)] [string]$Model,
        [Parameter(Mandatory)] [string]$BaseUrl
    )
    $cfg = Get-OllamaConfig
    $fallbk = [int]($cfg['context_tokens_fallback'] ?? 8192)
    $got = _ProbeContextTokensForHostStrict -Model $Model -BaseUrl $BaseUrl
    if ($null -ne $got) { return [int]$got }
    return $fallbk
}

# ---- P1 — Byte budget derived from live context, not literal ---------------
function Get-OllamaContextBytes {
    [CmdletBinding()] param(
        [Parameter(Mandatory)] [double]$Ratio,
        [int]$CharsPerToken = 4
    )
    if ($Ratio -le 0 -or $Ratio -gt 1) {
        throw [System.ArgumentException]::new("Ratio must be in (0, 1]; got $Ratio")
    }
    $d = _Discover
    return [int]($d.ContextTokens * $Ratio * $CharsPerToken)
}

# ---- P3 — Cooldown sentinel (SHARED with Python) ---------------------------
function _CooldownRemaining {
    # LEGACY: reads the GLOBAL sidecar only. Retained for backward-compat;
    # new code paths call _CooldownRemainingFor to key on host name.
    if (-not (Test-Path $Script:CooldownPath)) { return 0 }
    try {
        $until = [double](Get-Content -Raw $Script:CooldownPath).Trim()
        $now   = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
        $rem   = [int]($until - $now)
        if ($rem -le 0) {
            Remove-Item $Script:CooldownPath -ErrorAction SilentlyContinue
            return 0
        }
        return $rem
    } catch { return 0 }
}

function _SetCooldown {
    # LEGACY: writes the GLOBAL sidecar only. Retained for backward-compat;
    # new code paths call _SetCooldownFor to key on host name.
    param([int]$Seconds)
    $until = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + $Seconds
    Set-Content -Path $Script:CooldownPath -Value ([string]$until) -Encoding utf8
}

function _SanitizeHostForPath {
    # Twin of Python _sanitize_host_for_path — preserves alphanumeric +
    # hyphen + underscore; other bytes become underscore. Prevents path
    # traversal + OS-illegal chars (colon on Windows, slash, backslash).
    # db-sme Batch-2 NTH#4 fold: empty sanitize -> '_unnamed_' so an
    # empty name never yields 'ollama_offload_cooldown..until' (double-dot).
    param([Parameter(Mandatory)] [string]$Name)
    $sanitized = -join ($Name.ToCharArray() | ForEach-Object {
        if ($_ -match '[A-Za-z0-9_-]') { $_ } else { '_' }
    })
    if ([string]::IsNullOrEmpty($sanitized)) { return '_unnamed_' }
    return $sanitized
}

function _CooldownPathFor {
    # Per-host sidecar path: $env:TEMP/ollama_offload_cooldown.<host>.until.
    # Distinct per host so benching hosts.secondary does NOT bench hosts.primary.
    # Twin of Python _cooldown_path_for.
    param([Parameter(Mandatory)] [string]$HostName)
    $safe = _SanitizeHostForPath -Name $HostName
    return (Join-Path $env:TEMP "ollama_offload_cooldown.$safe.until")
}

function _CooldownRemainingFor {
    # Backward-compat OR: reads BOTH the per-host
    # sidecar AND the legacy GLOBAL sidecar; either being in the future
    # counts. Returns the LONGER remaining. Twin of Python _in_cooldown_for.
    param([Parameter(Mandatory)] [string]$HostName)
    $perHostPath = _CooldownPathFor -HostName $HostName
    $maxRem = 0
    $now    = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    foreach ($p in @($perHostPath, $Script:CooldownPath)) {
        if (-not (Test-Path $p)) { continue }
        try {
            $until = [double](Get-Content -Raw $p).Trim()
            $rem = [int]($until - $now)
            if ($rem -gt 0) {
                if ($rem -gt $maxRem) { $maxRem = $rem }
            }
            else {
                # db-sme Batch-2 NTH#3 fold: unlink expired sidecar (mirror
                # of the legacy _CooldownRemaining cleanup). Per-host sidecars
                # otherwise accumulate one file per host name ever benched.
                Remove-Item $p -ErrorAction SilentlyContinue
            }
        } catch { }
    }
    return $maxRem
}

function _SetCooldownFor {
    # Arm the per-host cooldown — benches ONE host,
    # leaves the others callable. Twin of Python _set_cooldown_for.
    param(
        [Parameter(Mandatory)] [string]$HostName,
        [Parameter(Mandatory)] [int]$Seconds
    )
    $until = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + $Seconds
    $path  = _CooldownPathFor -HostName $HostName
    Set-Content -Path $path -Value ([string]$until) -Encoding utf8
}

# ---- P3 + P4 — the ONE call surface ---------------------------------------
function _HostPin {
    # A host entry's model pin, StrictMode-safe: host objects may be hashtables or objects with or without a
    # Model property (tests mock both), and reading a missing property throws under StrictMode.
    param($HostEntry)
    if ($null -eq $HostEntry) { return $null }
    if ($HostEntry -is [System.Collections.IDictionary]) { return $HostEntry['Model'] }
    if ($HostEntry.PSObject.Properties.Name -contains 'Model') { return $HostEntry.Model }
    return $null
}

function _ModelKey {
    # Twin of Python _model_key: Ollama resolves an untagged name to ':latest' server-side.
    param([string]$Name)
    $n = "$Name".Trim()
    $last = ($n -split '/')[-1]
    if ($last -like '*:*') { return $n } else { return "$n`:latest" }
}

function _KeepAliveMemoPath {
    # Twin of Python _keepalive_memo_path: the SAME file, so both twins share the last confirmed decision.
    param([string]$BaseUrl)
    return (Join-Path $env:TEMP "ollama_offload_keepalive.$(_SanitizeHostForPath -Name $BaseUrl).json")
}

function _PolicyKeepAlive {
    # Twin of Python _policy_keep_alive. [long]-1 when /api/ps lists the model with a Forever expires_at
    # (year > 2100); $null (no field) for a finite TTL or not loaded. When /api/ps cannot be read, reuse the
    # last CONFIRMED decision from the shared memo (omitting on a probe error would end a Forever pin for good).
    param([string]$Model, [string]$BaseUrl)
    $key = _ModelKey $Model
    $memo = _KeepAliveMemoPath -BaseUrl $BaseUrl
    try { $ps = Invoke-RestMethod -Method Get -Uri ($BaseUrl + '/api/ps') -TimeoutSec 5 }
    catch {
        try {
            $seen = Get-Content -Raw -Path $memo -ErrorAction Stop | ConvertFrom-Json -AsHashtable
            if ($seen.ContainsKey($key) -and $seen[$key] -eq $true) { return [long]-1 }
        } catch {}
        return $null
    }
    $forever = $false
    if ($null -ne $ps -and $ps.PSObject.Properties.Name -contains 'models') {
        foreach ($m in @($ps.models)) {
            $names = @()
            if ($m.PSObject.Properties.Name -contains 'name')  { $names += (_ModelKey $m.name) }
            if ($m.PSObject.Properties.Name -contains 'model') { $names += (_ModelKey $m.model) }
            if ($names -notcontains $key) { continue }
            if ($m.PSObject.Properties.Name -contains 'expires_at' -and $null -ne $m.expires_at) {
                # Invoke-RestMethod / ConvertFrom-Json turn the ISO string into a [DateTime]; its text form is
                # culture-formatted, so read .Year. A raw string (other deserializers) is parsed from its start.
                if ($m.expires_at -is [datetime]) { $forever = $m.expires_at.Year -gt 2100 }
                else {
                    $exp = "$($m.expires_at)"; $year = 0
                    $forever = ($exp.Length -ge 4 -and [int]::TryParse($exp.Substring(0, 4), [ref]$year) -and $year -gt 2100)
                }
            }
            break
        }
    }
    # Missing, empty or corrupt memo: start over (skipping the write left it bad for good).
    $seen = $null
    try { $seen = Get-Content -Raw -Path $memo -ErrorAction Stop | ConvertFrom-Json -AsHashtable -ErrorAction Stop } catch {}
    if ($seen -isnot [System.Collections.IDictionary]) { $seen = @{} }
    $seen[$key] = $forever
    try {
        # Atomic: sibling temp file, then replace (twin of Python os.replace), so no reader sees a torn file.
        $tmp = "$memo.$PID.tmp"
        Set-Content -Path $tmp -Value ($seen | ConvertTo-Json -Compress) -Encoding utf8 -ErrorAction Stop
        Move-Item -Path $tmp -Destination $memo -Force -ErrorAction Stop
    } catch {
        # Not fatal (the memo is a hint), but never leave the temp file behind.
        Remove-Item -Path $tmp -Force -ErrorAction SilentlyContinue
    }
    if ($forever) { return [long]-1 }
    return $null
}

function _InvokeOllamaCallOnce {
    <#
    .SYNOPSIS
      Single-shot Ollama call — one host, no failover. Twin of Python
      _call_ollama_once. The public Invoke-OllamaCall orchestrates failover
      across hosts by catching OllamaUnavailable from this helper and trying
      the next host in the failover chain.
    .PARAMETER TaskPrompt
      The full prompt string.
    .PARAMETER Schema
      Optional hashtable = JSON schema. When set, Ollama enforces server-side (P4).
    .PARAMETER System
      Optional system message.
    .OUTPUTS
      When -Schema is set: PSCustomObject/hashtable parsed from JSON.
      When -Schema is not set: [string] raw content.
    .NOTES
      Throws [OllamaUnavailable] if cooldown is active or the host is unreachable.
      Throws [OllamaCallError] on non-recoverable call failure after retries.
    #>
    [CmdletBinding()] param(
        [Parameter(Mandatory)] [string]$TaskPrompt,
        [hashtable]$Schema,
        [string]$System,
        # PER-CALL TEMPERATURE OVERRIDE. Untyped-with-$null-default
        # rather than [double] on purpose: [double] defaults to 0, which is
        # indistinguishable from a caller deliberately pinning 0 and would silently
        # override the configured default on EVERY call that omitted the parameter.
        # $null means "not supplied" and falls through to _ResolveDefaultTemperature.
        $Temperature = $null,
        # ---- PARITY BLOCK ------------------------------------------
        # Python call_ollama exposed 14 parameters; this twin exposed 8. Enumerated gap:
        # Model, TimeoutSec, Think, KeepAlive, Logprobs, TopLogprobs. All six added here.
        # $null defaults throughout so "not supplied" stays distinguishable from an
        # explicit value — the same reason -Temperature is untyped (a [bool] Think would
        # default to $false and silently send think:false on every call).
        [string]$Model,
        [int]$TimeoutSec = 0,          # 0 = use module/config default
        $Think = $null,                # top-level Ollama field, NOT nested in options
        $KeepAlive = $null,
        [switch]$Logprobs,
        [int]$TopLogprobs = 5,
        [double]$InputRatio = 0,
        [int]$CharsPerToken = 4,
        # Images for a vision model (paths or byte arrays), sent base64 on the user message. Parity: Python images=.
        [object[]]$Images = $null,
        # per-call host override. When set, this call
        # resolves the named host via _ResolveHostByName + uses THAT host's
        # url/model for THIS invocation only — bypasses the module-cached
        # $Script:ActiveHost. Unknown name raises OllamaConfigError (typo trap
        # symmetric with the OLLAMA_OFFLOAD_HOST env-driven path). Twin of Python
        # `call_ollama(host=<name>)`. `-HostName` (not `-Host`) avoids clash
        # with the PowerShell automatic `$Host` variable.
        [string]$HostName
    )

    # Per-host cooldown gate — resolved AFTER _ResolveHostByName below
    # (fold sequence: typo trap first, then cooldown check on the
    # RESOLVED host). Kept as a placeholder; the actual check runs post-
    # resolution to key on the correct host name.

    $cfg          = Get-OllamaConfig
    $maxRetries   = [int](_EnvOr 'OLLAMA_OFFLOAD_MAX_RETRIES'   ($cfg['max_retries']   ?? 3))
    $baseBackoff  = [double](_EnvOr 'OLLAMA_OFFLOAD_BASE_BACKOFF_S' ($cfg['base_backoff_s'] ?? 1.0))
    # Config-key parity with ollama_offload_config.json + ollama_offload.py:
    #   cooldown_on_fail_s (JSON L19, py L297) — NOT `cooldown_s`
    #   timeout_s          (JSON L15, py L102) — NOT `call_timeout_s`
    # The previous names silently fell through to hardcoded defaults; config tuning
    # was inert. Env-var names (OLLAMA_OFFLOAD_COOLDOWN_S / OLLAMA_OFFLOAD_CALL_TIMEOUT_S) are kept
    # as-declared in this module's docstring.
    $cooldownOnFail = [int](_EnvOr 'OLLAMA_OFFLOAD_COOLDOWN_S' ($cfg['cooldown_on_fail_s'] ?? 300))
    $callTimeout  = [int](_EnvOr 'OLLAMA_OFFLOAD_CALL_TIMEOUT_S' ($cfg['timeout_s'] ?? 180))

    # Model resolution ladder (F1-F5, Python parity `_call_ollama_once`:711).
    # Precedence (highest first):
    #   1. -Model per-call arg — caller's explicit intent
    #   2. OLLAMA_OFFLOAD_MODEL env — ops override / CI pin (F2)
    #   3. per-host config pin `hosts.<name>.model`
    #   4. per-host runtime discovery (F3) — probes the RESOLVED host, not
    #      the module-active one, so a `-HostName` escape hatch or failover
    #      does not receive the active host's discovered model
    #   5. F5 hint fallback: when active discovery fell to hint, retry against
    #      per-call base_url; if still hint, raise OllamaCallError
    #   6. active-host default from `_Discover` (module cache)
    #
    # Context-tokens F4 identity guard: when the effective model is
    # DEFAULT_MODEL *and* the call host is the module-active host, reuse the
    # cached ContextTokens; otherwise probe (model, base_url) fresh so a
    # same-model fleet at different num_ctx does not over-fill the wire.
    # c0961a3 (i/v): strip on read; empty-after-strip = UNSET so the ladder falls through.
    $envModelOverride = _EnvOr 'OLLAMA_OFFLOAD_MODEL' $null
    if ($envModelOverride) { $envModelOverride = $envModelOverride.Trim() }
    $activeHost = _ResolveActiveHost
    # Cooldown FIRST, before any discovery probe (twin of Python): a benched host is not probed again, since
    # each probe to a dead host costs its timeout. The later check below stays for the resolved host.
    $preHost = if ($HostName) { _ResolveHostByName -Name $HostName } else { $activeHost }
    $preCooldown = _CooldownRemainingFor -HostName $preHost.Name
    if ($preCooldown -gt 0) {
        throw [OllamaUnavailable]::new("Ollama host=$($preHost.Name) in cooldown for ${preCooldown}s more (per-host sidecar: $(_CooldownPathFor -HostName $preHost.Name))")
    }
    if ($HostName) {
        # Per-call host override — skip module `_Discover` (that would probe
        # the WRONG host + block a valid failover on OllamaUnavailable).
        $callHost    = _ResolveHostByName -Name $HostName
        $callChatUrl = $callHost.Url
        $callBase    = ($callChatUrl -replace '/api/[^/]+/?$', '')
        if ($Model) {
            $effectiveModel = $Model
        } elseif ($envModelOverride) {
            $effectiveModel = $envModelOverride
        } elseif ($callHost.Model) {
            $effectiveModel = $callHost.Model
        } else {
            # F3: probe THIS host, not the module-active one. Sets
            # $Script:DefaultModelSource so the F5 retry can see 'hint'.
            $effectiveModel = _DiscoverModelForHost -BaseUrl $callBase
            # c0961a3 (ii): F3 hint-guard. cfdcff9 restored this branch but
            # left it fail-open: _DiscoverModelForHost returns $null
            # if /api/ps AND /api/tags both fail on the secondary too. The F5
            # elif below never fires (F3 already matched), so the hint would
            # ship. Mirror the F5 raise: if source is 'hint' after this probe,
            # the reachable secondary could not answer — raise OllamaUnavailable
            # so the failover orchestrator walks to the next host.
            if ($Script:DefaultModelSource -eq 'hint') {
                # Discovery failed because the host does not answer at all: bench it, as a transport failure
                # would, so later calls short-circuit on the cooldown (twin of Python).
                try { Invoke-RestMethod -Method Get -Uri ($callBase + '/api/version') -TimeoutSec 4 | Out-Null }
                catch {
                    _SetCooldownFor -HostName $callHost.Name -Seconds ([int](_EnvOr 'OLLAMA_OFFLOAD_COOLDOWN_S' ((Get-OllamaConfig)['cooldown_on_fail_s'] ?? 300)))
                    throw [OllamaUnavailable]::new("Ollama unreachable at $callBase (model discovery); per-host cooldown engaged")
                }
                throw [OllamaUnavailable]::new(
                    "model discovery found no model for host=$($callHost.Name) at $callBase. " +
                    "Set OLLAMA_OFFLOAD_MODEL, add ``model`` to the host entry, or ensure /api/ps + /api/tags " +
                    "answer with an installed model before calling.")
            }
        }
        # F4: context tokens keyed to (model, per-call base_url). Fallback
        # to $callHost.ContextTokensFallback ONLY when the probe returned
        # <= 0 (the helper already applies fallback internally).
        $effectiveContextTokens = _DiscoverContextTokensForHost -Model $effectiveModel -BaseUrl $callBase
        if ($effectiveContextTokens -le 0) { $effectiveContextTokens = [int]$callHost.ContextTokensFallback }
    } else {
        # Active-host path — `_Discover` caches module-scope. Only probe
        # freshly if the ladder chooses a model that _Discover did not pick.
        $d = _Discover     # may throw OllamaUnavailable
        $callHost    = $activeHost
        $callChatUrl = "$($d.BaseUrl)/api/chat"
        $callBase    = $d.BaseUrl
        if ($Model) {
            $effectiveModel = $Model
        } elseif ($envModelOverride) {
            $effectiveModel = $envModelOverride
        } elseif (_HostPin $callHost) {
            # Python parity: a per-host config pin outranks discovery on the ACTIVE host too.
            # This twin skipped it here, so the same config sent a different model per language.
            $effectiveModel = _HostPin $callHost
        } elseif ($Script:DefaultModelSource -eq 'hint' -or -not $d.Model) {
            # F5: active-host import-time discovery fell back to the
            # no model. Retry against the resolved base before shipping
            # a probably-wrong homelab name. Parity note: the Python twin
            # raises OllamaCallError when the retry ALSO returns 'hint'; the
            # bug-compat mirror follows Python's current behavior — a fix
            # commit is pending upstream and will need re-porting.
            $effectiveModel = _DiscoverModelForHost -BaseUrl $callBase
            if ($Script:DefaultModelSource -eq 'hint') {
                # c0961a3 (iii): was OllamaCallError; the failover orchestrator
                # in Invoke-OllamaCall only catches OllamaUnavailable to walk
                # the chain. A hint-fallback on the primary must let the
                # failover chain be walked, not bubble as an unrecoverable
                # call error. Python parity: raise OllamaUnavailable.
                # Discovery failed because the host does not answer at all: bench it, as a transport failure
                # would, so later calls short-circuit on the cooldown (twin of Python).
                try { Invoke-RestMethod -Method Get -Uri ($callBase + '/api/version') -TimeoutSec 4 | Out-Null }
                catch {
                    _SetCooldownFor -HostName $callHost.Name -Seconds ([int](_EnvOr 'OLLAMA_OFFLOAD_COOLDOWN_S' ((Get-OllamaConfig)['cooldown_on_fail_s'] ?? 300)))
                    throw [OllamaUnavailable]::new("Ollama unreachable at $callBase (model discovery); per-host cooldown engaged")
                }
                throw [OllamaUnavailable]::new(
                    "model discovery found no model for host=$($callHost.Name) at $callBase. " +
                    "Set OLLAMA_OFFLOAD_MODEL, add ``model`` to the host entry, or ensure /api/ps + /api/tags " +
                    "answer with an installed model before calling.")
            }
            # c0961a3 (ii CRITICAL): retry succeeded. Refresh the module
            # cache too, or the NEXT call falls through to the else-branch
            # below (`$effectiveModel = $d.Model`) and ships the stale hint
            # — the sticky-hint regression 70e0f3c left in. Python parity:
            # `global DEFAULT_MODEL; DEFAULT_MODEL = _effective_model`.
            #
            # 872de70 (A) mirror: also refresh ContextTokens. Because
            # `_Discover` returns `$Script:Discovered` by REFERENCE, the
            # local `$d.Model` above just flipped to `$effectiveModel` and
            # the F4 identity guard at :768 (`$effectiveModel -eq $d.Model`)
            # is now TRUE by construction from call 2 onward — the guard
            # ships the cached `$d.ContextTokens` on every subsequent call
            # against this host. Without refreshing it, the import-time
            # hint-era num_ctx (possibly 8192 fallback or an /api/show
            # architectural value for a model that isn't even loaded on the
            # recovered host) travels forever.
            #
            # DA-round4 (A+B) + DA-round5 (composition) mirror of 1fbf67c:
            # probe context AND commit both writes atomically under
            # $Script:F5RefreshLock. Three coupled fixes:
            #   A — `_ProbeContextTokensForHostStrict` returns $null when the
            #       probe fell through to the fallback constant (transient
            #       /api/show error, model not in /api/ps yet). Writing that
            #       fallback back to $Script:Discovered.ContextTokens would
            #       CLOBBER a possibly-more-accurate import-time value.
            #       Skip the write on the strict-$null signal.
            #   B — the prior shape wrote .Model, then BLOCKED up to ~10s
            #       inside `_DiscoverContextTokensForHost`, then wrote
            #       .ContextTokens. A concurrent reader between the two
            #       writes saw (new_model, old_tokens).
            #   composition (DA-round5) — Fix-A's $null-skip and Fix-B's
            #       under-lock-commit COMPOSE into a race when the probe is
            #       taken OUTSIDE the lock. Repro: writer B probes ctx=98304
            #       for model B, takes lock, writes (Model=B, ctx=98304).
            #       Writer A concurrently probes strict → $null (transient
            #       error), takes lock, writes Model=A but SKIPS the ctx
            #       write per Fix A. Final pair: (Model=A, ctx=98304-
            #       belongs-to-B) — a cross-model pair, exactly what the
            #       lock was supposed to prevent. Fix: probe INSIDE the
            #       lock so A's probe runs after B releases and sees fresh
            #       state, or A's $null-skip preserves B's self-consistent
            #       pair. Trade-off: lock held ~10s during strict probe.
            #       F5 is a rare, slow recovery path; the extended hold is
            #       intended.
            # DA-round6 (residual) mirror of f605783: even with the probe
            # INSIDE the lock, a stubborn transient (persistent /api/show
            # 500, model-reload window) can still return $null to a writer
            # that holds the lock. The prior shape wrote .Model
            # unconditionally and skipped .ContextTokens on $null —
            # producing a cross-model pair (Model=A, CTX=prior-writer-B's-
            # value). Fix: atomic all-or-nothing. On strict-$null, SKIP
            # BOTH writes and preserve whatever coherent pair
            # $Script:Discovered already held (import-time hint pair, or a
            # prior successful writer's pair). A forfeited advance is
            # cheaper than a corrupted global; the next call re-attempts
            # recovery cleanly. F5 is a rare, slow path — the trade-off
            # is intentional.
            # Python parity: `with _F5_REFRESH_LOCK: _new_ctx =
            # _probe_context_tokens_strict(...); if _new_ctx is not None:
            # DEFAULT_MODEL = _effective_model;
            # DEFAULT_CONTEXT_TOKENS = _new_ctx`.
            $Script:F5RefreshLock.Wait()
            try {
                $newCtx = _ProbeContextTokensForHostStrict -Model $effectiveModel -BaseUrl $callBase
                if ($null -ne $newCtx) {
                    $Script:Discovered.Model = $effectiveModel
                    $Script:Discovered.ContextTokens = [int]$newCtx
                }
                # else: skip BOTH writes — atomic all-or-nothing; next call re-attempts
            } finally {
                [void]$Script:F5RefreshLock.Release()
            }
        } else {
            $effectiveModel = $d.Model
        }
        # F4 identity guard: reuse cached ContextTokens only when both model
        # AND host match the active-cache tuple.
        if ($effectiveModel -eq $d.Model) {
            $effectiveContextTokens = [int]$d.ContextTokens
        } else {
            $effectiveContextTokens = _DiscoverContextTokensForHost -Model $effectiveModel -BaseUrl $callBase
        }
    }

    # Parity: Python image_context_tokens. Vision calls cap num_ctx so the vision encoder (~248 MiB mmproj)
    # fits beside the KV cache (RTX 3090, qwen3.6:35b, 2026-11-14: 98304 -> HTTP 500 cudaMalloc OOM;
    # 49152 -> answered in 9.3 s). 0 = no cap.
    if ($Images -and $Images.Count -gt 0) {
        $imgCap = [int]((Get-OllamaConfig)['image_context_tokens'] ?? 49152)
        if ($imgCap -gt 0 -and $effectiveContextTokens -gt $imgCap) { $effectiveContextTokens = $imgCap }
    }

    # per-host cooldown check keyed on the RESOLVED
    # host. Reads the per-host sidecar OR the legacy GLOBAL sidecar (backward-
    # compat "all benched" signal). A sibling host in cooldown does NOT block
    # us — the entire point of per-host scoping. Twin of Python
    # _in_cooldown_for at call_ollama (fold).
    $perHostCooldown = _CooldownRemainingFor -HostName $callHost.Name
    if ($perHostCooldown -gt 0) {
        throw [OllamaUnavailable]::new(
            "Ollama host=$($callHost.Name) in cooldown for ${perHostCooldown}s more " +
            "(per-host sidecar: $(_CooldownPathFor -HostName $callHost.Name); " +
            "legacy global: $($Script:CooldownPath))"
        )
    }

    # Budget refusal (twin of Python input_ratio), after the cooldown check above. This twin has no
    # always-on reachability pre-flight, so before calling a prompt "too large" it checks /api/version: a
    # down host is OllamaUnavailable (cooldown armed, as a transport failure would), never "too large".
    if ($InputRatio -gt 0) {
        $budget = [int][Math]::Floor($effectiveContextTokens * $InputRatio * $CharsPerToken)
        $chars = $TaskPrompt.Length + $(if ($System) { $System.Length } else { 0 })
        if ($chars -gt $budget) {
            try { Invoke-RestMethod -Method Get -Uri ($callBase + '/api/version') -TimeoutSec 4 | Out-Null }
            catch {
                _SetCooldownFor -HostName $callHost.Name -Seconds $cooldownOnFail
                throw [OllamaUnavailable]::new("Ollama unreachable at $callBase; per-host cooldown engaged")
            }
            $strict = _ProbeContextTokensForHostStrict -Model $effectiveModel -BaseUrl $callBase
            throw [OllamaPromptTooLarge]::new($chars, $budget, $InputRatio, [int]$effectiveContextTokens,
                ($null -ne $strict -and [int]$strict -eq [int]$effectiveContextTokens))
        }
    }

    $messages = @()
    if ($System) { $messages += @{ role = 'system'; content = $System } }
    $userMessage = @{ role = 'user'; content = $TaskPrompt }
    if ($Images -and $Images.Count -gt 0) {
        $userMessage.images = @($Images | ForEach-Object {
            if ($_ -is [byte[]]) { [Convert]::ToBase64String($_) }
            elseif (($_ -is [string] -or $_ -is [System.IO.FileInfo]) -and (Test-Path -LiteralPath $_ -PathType Leaf)) { [Convert]::ToBase64String([IO.File]::ReadAllBytes((Resolve-Path -LiteralPath $_).Path)) }
            else { throw "images: expected a byte array or a path to an existing file, got '$_'" }
        })
    }
    $messages += $userMessage

    # Parity: `temperature` joins `num_ctx` here. Previously this twin sent
    # num_ctx ONLY and Python sent temperature ONLY, so the same logical call produced a
    # different wire body per language. Both keys now travel together in both twins.
    $effectiveTemperature = if ($null -ne $Temperature) { [double]$Temperature }
                            else { _ResolveDefaultTemperature }
    # Parity: this twin computed $keepAlive and then never put it in the body, so the
    # server applied its own default while the Python twin pinned it. Set keep_alive
    # explicitly: a large model can occupy most of a GPU's memory, so a short TTL evicts
    # it between calls and the next call pays a full reload -- which looks like a slow
    # model rather than an eviction. Precedence mirrors Python's
    # _resolve_default_keep_alive:
    #   OLLAMA_OFFLOAD_KEEP_ALIVE -> config.keep_alive -> -1 (resident)
    # NOT the '5m' reported by /api/show: that is the model's advertised default, not an
    # instruction to the client, and treating it as one is how the eviction happens.
    # Python parity (_resolve_default_keep_alive): env -> config (an explicit null sends NO field) ->
    # "auto" when the key is absent. Before this, a config null fell through to -1 here while Python omitted.
    $effectiveKeepAlive = _EnvOr 'OLLAMA_OFFLOAD_KEEP_ALIVE' $null
    # Python parity: an env value that parses as an integer is sent AS one. The string "-1" is a 400 (Go
    # time.Duration needs a unit), and a 400 here is retried and benches the host.
    if ($effectiveKeepAlive -is [string]) { $kaInt = 0L; if ([long]::TryParse($effectiveKeepAlive.Trim(), [ref]$kaInt)) { $effectiveKeepAlive = $kaInt } }
    if ($null -eq $effectiveKeepAlive -or $effectiveKeepAlive -eq '') {
        $cfgKA = (Get-OllamaConfig)
        $effectiveKeepAlive = if ($cfgKA -is [System.Collections.IDictionary] -and $cfgKA.Contains('keep_alive')) { $cfgKA['keep_alive'] } else { 'auto' }
    }
    # Parity: per-call -Model and -KeepAlive now override the resolved defaults,
    # matching Python's model= / keep_alive= kwargs. (PowerShell names are case-insensitive: a local
    # `$keepAlive = '5m'` here, and `$keepAlive = $d.KeepAlive` from /api/show, used to OVERWRITE the -KeepAlive
    # parameter, so every call sent '5m' -- the eviction this block exists to prevent. Both are gone.)
    if ($Model) { $effectiveModel = $Model }
    if ($null -ne $KeepAlive -and $KeepAlive -ne '') { $effectiveKeepAlive = $KeepAlive }
    # "auto": conform to the loaded model (twin of Python _policy_keep_alive). Send int -1 only when /api/ps
    # shows this model already pinned Forever (expires_at year > 2100); otherwise send NO field. Every call
    # re-arms the host's residency timer, so always sending -1 turned any short load into a permanent pin.
    if ($effectiveKeepAlive -is [string] -and $effectiveKeepAlive.Trim().ToLowerInvariant() -eq 'auto') {
        $effectiveKeepAlive = _PolicyKeepAlive -Model $effectiveModel -BaseUrl $callBase
    }

    if ($TimeoutSec -gt 0) { $callTimeout = $TimeoutSec }   # per-call override (Python timeout_s)

    $body = @{
        model      = $effectiveModel
        messages   = $messages
        stream     = $false
        options    = @{
            num_ctx     = $effectiveContextTokens
            temperature = $effectiveTemperature
        }
    }
    if ($Schema) { $body.format = $Schema }

    # `think` is a TOP-LEVEL field on Ollama /api/chat — a sibling of stream/format/options,
    # NOT nested inside options. The Python twin records that an in-options placement was a
    # proven no-op, so this twin must not repeat it. Guarded by $null so the default case
    # sends no field at all and the wire payload is unchanged for every existing caller.
    if ($null -ne $Think) { $body.think = [bool]$Think }

    # logprobs: Ollama returns token-level probabilities only when asked. Requested at the
    # top level alongside think; absence in the RESPONSE therefore means "not requested or
    # unsupported by this build", never an empty-but-real distribution.
    if ($Logprobs) {
        $body.logprobs = $true
        if ($TopLogprobs -gt 0) { $body.top_logprobs = $TopLogprobs }
    }

    $lastErr = $null
    # Both twins report elapsed_s, eval_tokens and prompt_tokens in _meta. The token
    # counts come off the same response object the call already receives, so there is no
    # extra request; the elapsed time is a stopwatch around the retry loop.
    if ($null -ne $effectiveKeepAlive -and "$effectiveKeepAlive" -ne '') { $body['keep_alive'] = $effectiveKeepAlive }
    $callSw = [System.Diagnostics.Stopwatch]::StartNew()
    for ($attempt = 1; $attempt -le $maxRetries; $attempt++) {
        try {
            $resp = Invoke-RestMethod -Method Post -Uri $callChatUrl `
                        -ContentType 'application/json' `
                        -Body ($body | ConvertTo-Json -Depth 12 -Compress) `
                        -TimeoutSec $callTimeout
            $content = $resp.message.content
            if ($Schema) {
                try {
                    $parsed = ($content | ConvertFrom-Json -AsHashtable -NoEnumerate)   # -NoEnumerate: '[{...}]' must stay an array
                    # Python parity: a schema call promises a JSON OBJECT carrying the schema's required
                    # top-level keys. This twin never checked the keys (a reply missing them was returned as
                    # a success), and a non-object reply only failed by accident, on the _meta assignment.
                    # Both are model faults: they throw here and the catch below raises OllamaCallError.
                    if ($parsed -isnot [hashtable]) {
                        throw "content was JSON but not an object ($(if ($null -eq $parsed) { 'null' } else { $parsed.GetType().Name }))"
                    }
                    $required = if ($Schema -is [System.Collections.IDictionary] -and $Schema.Contains('required')) { @($Schema['required']) } else { @() }
                    foreach ($key in $required) {
                        if (-not $parsed.ContainsKey($key)) { throw "missing required key '$key': keys=$(@($parsed.Keys) -join ',')" }
                    }
                    # eval_count / prompt_eval_count come straight off $resp. The property
                    # probes are StrictMode-safe on purpose: under Set-StrictMode -Version
                    # Latest, reading a field an older server did not send THROWS, where
                    # Python's .get() would quietly return None. That asymmetry is the
                    # sharpest form of twin drift, and it is why parity is tested rather
                    # than assumed.
                    $evalTok = if ($resp.PSObject.Properties.Name -contains 'eval_count') { $resp.eval_count } else { $null }
                    $promptTok = if ($resp.PSObject.Properties.Name -contains 'prompt_eval_count') { $resp.prompt_eval_count } else { $null }
                    $parsed['_meta'] = @{
                        model         = $effectiveModel
                        active_host   = $callHost.Name
                        elapsed_s     = [math]::Round($callSw.Elapsed.TotalSeconds, 2)
                        eval_tokens   = $evalTok
                        prompt_tokens = $promptTok
                    }
                    return $parsed
                }
                catch {
                    # The host answered; the MODEL produced content that will not parse
                    # or does not carry the required keys. That is a model fault, so it
                    # raises OllamaCallError -- NOT OllamaUnavailable -- and deliberately
                    # does not arm the cooldown: the endpoint is healthy and benching it
                    # would punish every other consumer pointed at it.
                    #
                    # This previously retried and then fell out of the loop returning
                    # $null, where the Python twin raised immediately. A silent $null is
                    # the worst of both: the caller cannot tell a refusal from a success
                    # with no data. Parity with Python's behaviour is the contract.
                    throw [OllamaCallError]::new(
                        "Ollama content did not satisfy the schema: $($_.Exception.Message)")
                }
            }
            return $content
        } catch [OllamaCallError] {
            # A model fault raised by the schema branch above. Re-throw it
            # unchanged: no retry, no cooldown. Only transport failures reach
            # the handler below, and only they justify benching the host.
            throw
        } catch {
            $lastErr = $_.Exception.Message
            if ($attempt -lt $maxRetries) {
                $delay = [int]($baseBackoff * [Math]::Pow(2, $attempt - 1))
                Start-Sleep -Seconds $delay
                continue
            }
            # exhausted retries — arm the PER-HOST
            # cooldown so subsequent calls targeting THIS host no-op cleanly
            # while sibling hosts remain callable. Python parity:
            # _set_cooldown_for(_call_host['name'], ...).
            _SetCooldownFor -HostName $callHost.Name -Seconds $cooldownOnFail
            throw [OllamaUnavailable]::new("Ollama host=$($callHost.Name) call failed after $maxRetries attempts: $lastErr; per-host cooldown engaged")
        }
    }
}

$Script:RotationCounter = 0
$Script:RotationSidecarPath = Join-Path $env:TEMP 'ollama_offload_rotation.next'
$Script:ValidStrategies = @('primary', 'round_robin', 'weighted')

function _LoadRotationCounter {
    # twin of Python _load_rotation_counter.
    # Returns the persisted int or $null on absent / malformed / unreadable.
    if (-not (Test-Path $Script:RotationSidecarPath)) { return $null }
    try {
        return [int](Get-Content -Raw $Script:RotationSidecarPath).Trim()
    } catch { return $null }
}

function _PersistRotationCounter {
    # Twin of Python _persist_rotation_counter. Fail-silent on IO error.
    param([Parameter(Mandatory)] [int]$Value)
    try {
        Set-Content -Path $Script:RotationSidecarPath -Value ([string]$Value) -Encoding utf8
    } catch { }
}
$Script:BadStrategySeen = @{}

function _WarnOnceBadStrategy {
    # hipaa-sme Batch-3 NTH-1 fold — twin of Python _warn_once_bad_strategy.
    # One-shot Write-Warning per unknown strategy value seen this process.
    param([string]$Value)
    if ($Script:BadStrategySeen.ContainsKey($Value)) { return }
    $Script:BadStrategySeen[$Value] = $true
    $valid = ($Script:ValidStrategies -join ', ')
    Write-Warning "ollama_offload: unknown strategy '$Value', defaulting to 'primary' (valid: $valid)"
}

function _BuildRotationPool {
    # twin of Python _build_rotation_pool.
    # 'round_robin' yields each host name once (sorted). 'weighted' yields
    # each host `entry.weight` times (default 1). 'primary' returns empty.
    param([Parameter(Mandatory)] [string]$Strategy)
    $cfg      = Get-OllamaConfig
    $hostsMap = $cfg['hosts'] ?? @{}
    $names    = @($hostsMap.Keys | Sort-Object)
    if ($Strategy -eq 'round_robin') { return $names }
    if ($Strategy -eq 'weighted') {
        $pool = @()
        foreach ($n in $names) {
            $entry = $hostsMap[$n] ?? @{}
            $w = 1
            try {
                $rawWeight = $entry['weight']
                if ($null -ne $rawWeight) { $w = [Math]::Max(1, [int]$rawWeight) }
            } catch { $w = 1 }
            for ($i = 0; $i -lt $w; $i++) { $pool += $n }
        }
        return $pool
    }
    return @()
}

function _ResolveConsumerHost {
    # Twin of Python _resolve_consumer_host. Returns
    # the affinity host name for the named consumer if configured; otherwise
    # $null. Absent consumer sections are LEGAL; unknown host names are
    # caught by _ResolveHostByName downstream and surface as OllamaConfigError.
    # db-sme Batch-3 NTH-2 fold: type-guard the host field. PowerShell
    # implicit-stringifies non-string values (int, array), and a stringified
    # 'System.Object[]' would then bubble to OllamaConfigError — diverging
    # from the Python twin's silent None-fallthrough. Both are fail-closed
    # but the surface differed; the guard makes them symmetric.
    param([Parameter(Mandatory)] [string]$Consumer)
    $cfg = Get-OllamaConfig
    $section = $cfg[$Consumer]
    if (-not $section -or -not ($section -is [hashtable])) { return $null }
    $h = $section['host']
    if (-not ($h -is [string])) { return $null }
    if ([string]::IsNullOrWhiteSpace($h)) { return $null }
    return $h
}

function _NextHostByStrategy {
    # twin of Python _next_host_by_strategy.
    # Returns $null for 'primary' or empty pool; otherwise advances
    # $Script:RotationCounter modulo pool size, skipping cooldown'd hosts.
    # When every candidate is benched, returns pool[0] anyway so the caller
    # can propagate a clean OllamaUnavailable rather than looping forever.
    # db-sme Batch-3 NTH-1 fold: guard against Int32 overflow — PS `++` at
    # Int32.MaxValue silently wraps to MinValue giving a NEGATIVE index into
    # the pool (which PS legally treats as a from-end index — order flip).
    # Reset to 0 when nearing the ceiling. Python twin uses arbitrary-
    # precision int so this is a PS-only guard.
    param([Parameter(Mandatory)] [string]$Strategy)
    $pool = _BuildRotationPool -Strategy $Strategy
    if (-not $pool -or $pool.Count -eq 0) { return $null }
    if ($Script:RotationCounter -ge ([int]::MaxValue - 1000)) {
        $Script:RotationCounter = 0
    }
    # load persisted counter (cross-language sync) so a mixed
    # Py+PS caller sees a SHARED cursor. Fail-open on read errors.
    $persisted = _LoadRotationCounter
    if ($null -ne $persisted) { $Script:RotationCounter = $persisted }
    $n = $pool.Count
    for ($i = 0; $i -lt $n; $i++) {
        $idx = $Script:RotationCounter % $n
        $Script:RotationCounter++
        _PersistRotationCounter -Value $Script:RotationCounter
        $candidate = $pool[$idx]
        if ((_CooldownRemainingFor -HostName $candidate) -eq 0) { return $candidate }
    }
    return $pool[0]
}

function Invoke-OllamaCall {
    <#
    .SYNOPSIS
      Call Ollama with optional cross-host failover.
    .DESCRIPTION
      Twin of Python `call_ollama`. When -FailoverHosts (or
      `config.failover_hosts`) is set, iterates a chain
      [primary, ...failoverHosts] with duplicates removed and calls
      _InvokeOllamaCallOnce for each. A OllamaUnavailable from one host causes
      the orchestrator to try the next; a OllamaConfigError (typo trap)
      bubbles immediately.
    .PARAMETER TaskPrompt
      The full prompt string.
    .PARAMETER Schema
      Optional hashtable = JSON schema. When set, Ollama enforces server-side (P4).
    .PARAMETER System
      Optional system message.
    .PARAMETER HostName
      Pin the PRIMARY host for this call. Unknown name raises
      OllamaConfigError. When empty, the module-resolved active host is used.
    .PARAMETER FailoverHosts
      Ordered list of host names to try if the primary fails. When empty,
      sources from `config.failover_hosts` (empty list means "no failover"
      = single-host behaviour).
    .PARAMETER Strategy
      Rotation strategy for primary-host selection.
      One of 'primary' (default; single-host behaviour), 'round_robin' (each
      configured host in turn), or 'weighted' (each host repeated
      hosts.<name>.weight times, default 1). Per-call value wins over
      config.strategy. Only fires when -HostName + -Consumer do not already
      pin one. Rotation counter is process-scope; twin counters
      (Python + PS) are independent by design — see the multi-host precedence rules in the README
      drawer for cross-twin drift semantics.
    .PARAMETER Consumer
      Name of a consumer section (e.g. 'summarizer', 'classifier') —
      Per-consumer host affinity. When the section carries a `host`
      field, that value becomes the primary. Wins over -Strategy but loses
      to explicit -HostName. A consumer-pinned host still respects cooldown;
      pair with -FailoverHosts for resilience.
    .OUTPUTS
      Same shape as _InvokeOllamaCallOnce. When failover triggered (a
      non-primary host served), the returned hashtable (schema mode) grows
      _meta.failover_chain listing the hosts tried in order.
    .NOTES
      Throws [OllamaConfigError] if any name in the chain is unknown.
      Throws [OllamaUnavailable] if every host in the chain fails.
    #>
    [CmdletBinding()] param(
        [Parameter(Mandatory)] [string]$TaskPrompt,
        [hashtable]$Schema,
        [string]$System,
        [string]$HostName,
        [string[]]$FailoverHosts,
        # Per-call temperature override. Forwarded to EVERY host in the
        # failover chain: a retry that silently changed sampling would not be comparable
        # to the attempt it replaced. $null = fall through to _ResolveDefaultTemperature.
        $Temperature = $null,
        # rotation strategy for primary host selection.
        # 'primary' (default) uses the module-resolved active host. 'round_robin'
        # rotates across all configured hosts. 'weighted' rotates by
        # hosts.<name>.weight (default 1). Only fires when -HostName is not
        # pinned. Per-call value wins over config.strategy.
        [ValidateSet('', 'primary', 'round_robin', 'weighted')]
        [string]$Strategy = '',
        # per-consumer host affinity. Name of a
        # consumer section (e.g. 'summarizer', 'classifier'). When
        # set + the section carries a `host` field, that becomes the primary
        # unless -HostName is pinned. Twin of Python call_ollama(consumer=<name>).
        [string]$Consumer
    ,
        # Parity: mirrors _InvokeOllamaCallOnce and Python call_ollama.
        # All six are FORWARDED to every host in the failover chain: a retry that
        # silently dropped -Think or -Logprobs would not be comparable to the attempt
        # it replaced.
        [string]$Model,
        [int]$TimeoutSec = 0,
        $Think = $null,
        $KeepAlive = $null,
        [switch]$Logprobs,
        [int]$TopLogprobs = 5,
        # Twin of Python input_ratio: refuse a prompt larger than InputRatio x the num_ctx this call would
        # send (OllamaPromptTooLarge), after cooldown and reachability. 0 = no check.
        [double]$InputRatio = 0,
        [int]$CharsPerToken = 4,
        [object[]]$Images = $null)

    $cfg = Get-OllamaConfig
    if ($null -eq $FailoverHosts) {
        $configFailover = $cfg['failover_hosts']
        $FailoverHosts = @(if ($null -ne $configFailover) { $configFailover })
    }

    # per-consumer host affinity. Runs BEFORE strategy
    # so a consumer-pinned host is not overwritten by round-robin/weighted.
    if (-not $HostName -and $Consumer) {
        $consumerHost = _ResolveConsumerHost -Consumer $Consumer
        if ($consumerHost) { $HostName = $consumerHost }
    }

    # Strategy resolution — per-call wins, then config, then default.
    $effectiveStrategy = if ($Strategy) { $Strategy } else { ($cfg['strategy'] ?? 'primary') }
    if ($Script:ValidStrategies -notcontains $effectiveStrategy) {
        # hipaa-sme Batch-3 NTH-1 fold: warn once/process on unknown strategy.
        _WarnOnceBadStrategy -Value $effectiveStrategy
        $effectiveStrategy = 'primary'
    }
    if (-not $HostName -and $effectiveStrategy -in @('round_robin', 'weighted')) {
        $picked = _NextHostByStrategy -Strategy $effectiveStrategy
        if ($picked) { $HostName = $picked }
    }

    if (-not $FailoverHosts -or $FailoverHosts.Count -eq 0) {
        # Single-host behaviour — one host, one try.
        if ($HostName) {
            return _InvokeOllamaCallOnce -TaskPrompt $TaskPrompt -Schema $Schema -System $System -Temperature $Temperature -HostName $HostName -Model $Model -TimeoutSec $TimeoutSec -Think $Think -KeepAlive $KeepAlive -Logprobs:$Logprobs -TopLogprobs $TopLogprobs -InputRatio $InputRatio -CharsPerToken $CharsPerToken -Images $Images
        }
        return _InvokeOllamaCallOnce -TaskPrompt $TaskPrompt -Schema $Schema -System $System -Temperature $Temperature -Model $Model -TimeoutSec $TimeoutSec -Think $Think -KeepAlive $KeepAlive -Logprobs:$Logprobs -TopLogprobs $TopLogprobs -InputRatio $InputRatio -CharsPerToken $CharsPerToken -Images $Images
    }

    # Failover path — build ordered chain [primary, ...failover] dedup'd.
    $primaryName = if ($HostName) { $HostName } else { (_ResolveActiveHost).Name }
    $chain = @($primaryName)
    foreach ($fh in $FailoverHosts) {
        if ($chain -notcontains $fh) { $chain += $fh }
    }

    $lastErr = $null
    for ($i = 0; $i -lt $chain.Count; $i++) {
        $h = $chain[$i]
        try {
            $result = _InvokeOllamaCallOnce -TaskPrompt $TaskPrompt -Schema $Schema -System $System -Temperature $Temperature -HostName $h -Model $Model -TimeoutSec $TimeoutSec -Think $Think -KeepAlive $KeepAlive -Logprobs:$Logprobs -TopLogprobs $TopLogprobs -InputRatio $InputRatio -CharsPerToken $CharsPerToken -Images $Images
            if ($Schema -and $i -gt 0 -and $result -is [hashtable]) {
                # Failover fired — record the actual traversal for audit.
                if (-not $result.ContainsKey('_meta')) { $result['_meta'] = @{} }
                $result['_meta']['failover_chain'] = @($chain[0..$i])
            }
            return $result
        }
        catch [OllamaUnavailable] {
            $lastErr = $_.Exception.Message
            continue
        }
    }
    throw [OllamaUnavailable]::new("All $($chain.Count) hosts exhausted (chain=$($chain -join ', ')); last error: $lastErr")
}

function Get-OllamaHealthcheck {
    <#
    .SYNOPSIS
      Twin of Python `ollama_healthcheck` — probe /api/tags on EVERY host in
      ollama_offload_config.json:hosts. Strictly informational; no cooldown
      side-effects, no auto-routing.
    .PARAMETER TimeoutSec
      Per-probe timeout in seconds (default 4).
    .OUTPUTS
      Array of hashtables, sorted by host name for deterministic ordering:
        @{ Name; Url; Reachable; LatencyMs; ModelCount; Error }
      Reachable=$false + Error=<string> when the probe fails; the loop
      continues past a bad host.
    .NOTES
      Landed with the multi-host work. Failover / preferred-alternate selection
      landed alongside failover; healthcheck itself remains
      informational and does not auto-route.
    #>
    [CmdletBinding()] param([int]$TimeoutSec = 4)
    $cfg      = Get-OllamaConfig
    $hostsMap = $cfg['hosts'] ?? @{}
    $results  = @()
    foreach ($name in ($hostsMap.Keys | Sort-Object)) {
        $entry   = $hostsMap[$name] ?? @{}
        $chatUrl = $entry['url'] ?? $cfg['url'] ?? 'http://localhost:11434/api/chat'
        $base    = ($chatUrl -replace '/api/[^/]+/?$', '')
        $tagsUrl = "$base/api/tags"
        $sw      = [System.Diagnostics.Stopwatch]::StartNew()
        try {
            $data = Invoke-RestMethod -Method Get -Uri $tagsUrl -TimeoutSec $TimeoutSec
            $sw.Stop()
            $modelCount = if ($null -ne $data.models) { @($data.models).Count } else { 0 }
            $results += @{
                Name       = $name
                Url        = $chatUrl
                Reachable  = $true
                LatencyMs  = [int]$sw.ElapsedMilliseconds
                ModelCount = $modelCount
                Error      = $null
            }
        }
        catch {
            $sw.Stop()
            $msg = $_.Exception.Message
            if ($msg.Length -gt 200) { $msg = $msg.Substring(0, 200) }
            $results += @{
                Name       = $name
                Url        = $chatUrl
                Reachable  = $false
                LatencyMs  = [int]$sw.ElapsedMilliseconds
                ModelCount = $null
                Error      = $msg
            }
        }
    }
    return , $results
}

# ---- Small utility — probe reachability without consuming a real call ------
function Test-OllamaReachable {
    [CmdletBinding()] param()
    if ((_CooldownRemaining) -gt 0) { return $false }
    try {
        $baseUrl = _GetBaseUrl
        Invoke-RestMethod -Method Get -Uri "$baseUrl/api/tags" -TimeoutSec 4 | Out-Null
        return $true
    } catch { return $false }
}


function Test-OllamaProbe {
    <#
    .SYNOPSIS
      Twin of Python `probe_ollama()` — cheap up/down + reason, without making a model call.
    .OUTPUTS
      [pscustomobject] @{ Ok = [bool]; Reason = [string] }.  Python returns (bool, str);
      a named object is the idiomatic PS shape for the same two values.
    .NOTES
      Reports the CLIENT-SIDE cooldown distinctly from unreachability. Those are different
      faults and conflating them is what produced "the host entered a cooldown" when it was
      serving fine and only this workstation was benched.
    #>
    [CmdletBinding()] param()
    try {
        $rem = _CooldownRemaining
        if ($rem -gt 0) {
            return [pscustomobject]@{ Ok=$false; Reason="client-side cooldown active for ${rem}s (local breaker, NOT remote health)" }
        }
    } catch { }
    try {
        if (-not (Test-OllamaReachable)) {
            return [pscustomobject]@{ Ok=$false; Reason="unreachable at $(Get-OllamaActiveHost)" }
        }
    } catch {
        return [pscustomobject]@{ Ok=$false; Reason="probe failed: $($_.Exception.Message)" }
    }
    return [pscustomobject]@{ Ok=$true; Reason="reachable via $(Get-OllamaActiveHost)" }
}

function Get-OllamaStatus {
    <#
    .SYNOPSIS
      What this module will do on the next call to the ACTIVE host. Twin of Python status(): same keys.
    .OUTPUTS
      [pscustomobject] host, base_url, model, model_source (env|ps|tags|cfg|hint), context_tokens (the num_ctx
      a call would send), context_confirmed ($true only when a fresh strict probe reads a window equal to
      context_tokens; $false = the configured fallback or a changed host), cooldown_s (0 = callable).
    .NOTES
      Read this instead of $Script: internals. Costs one strict context probe.
    #>
    [CmdletBinding()] param()
    $d = _Discover
    $activeHost = _ResolveActiveHost
    $hostName = $activeHost.Name
    # The SAME ladder a call walks with no -Model: env > host pin > (hint: rediscover) > discovered.
    $envModel = _EnvOr 'OLLAMA_OFFLOAD_MODEL' $null
    if ($envModel) { $envModel = $envModel.Trim() }
    if ($envModel) { $model = $envModel; $source = 'env' }
    elseif (_HostPin $activeHost) { $model = _HostPin $activeHost; $source = 'cfg' }
    elseif ($Script:DefaultModelSource -eq 'hint' -or -not $d.Model) {
        # Probe WITHOUT side effects: _DiscoverModelForHost writes $Script:DefaultModelSource, and
        # leaving it 'ps'/'tags' while the cache still holds the hint made the next call skip its startup-miss recovery and send the hint.
        $savedSource = $Script:DefaultModelSource
        try { $model = _DiscoverModelForHost -BaseUrl $d.BaseUrl; $source = $Script:DefaultModelSource }
        finally { $Script:DefaultModelSource = $savedSource }
    }
    else { $model = $d.Model; $source = $Script:DefaultModelSource }
    $sent = if ($model -eq $d.Model) { [int]$d.ContextTokens } else { [int](_DiscoverContextTokensForHost -Model $model -BaseUrl $d.BaseUrl) }
    $strict = if ($model) { _ProbeContextTokensForHostStrict -Model $model -BaseUrl $d.BaseUrl } else { $null }
    return [pscustomobject]@{
        host              = $hostName
        base_url          = $d.BaseUrl
        model             = $model
        model_source      = $source
        context_tokens    = $sent
        context_confirmed = ($null -ne $strict -and [int]$strict -eq $sent)
        cooldown_s        = [int](_CooldownRemainingFor -HostName $hostName)
    }
}

function Clear-OllamaCooldown {
    <#
    .SYNOPSIS
      Remove the ACTIVE host's per-host cooldown sidecar and the legacy global one. Twin of Python
      clear_cooldown(). Returns the paths removed. Both twins read the same files.
    #>
    [CmdletBinding()] param()
    $removed = @()
    foreach ($path in @((_CooldownPathFor -HostName (Get-OllamaActiveHost)), $Script:CooldownPath)) {
        if (Test-Path $path) { Remove-Item -Path $path -Force; $removed += $path }
    }
    return $removed
}

Export-ModuleMember -Function `
    Get-OllamaConfig, Get-OllamaConsumerConfig, Get-OllamaContextBytes, `
    Invoke-OllamaCall, Test-OllamaReachable, Get-OllamaActiveHost, `
    Get-OllamaHealthcheck, Test-OllamaProbe, Get-OllamaStatus, Clear-OllamaCooldown, `
    Get-OllamaLoadedModels, Invoke-OllamaUnload
