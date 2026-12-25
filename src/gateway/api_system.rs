use std::convert::Infallible;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use axum::extract::{Extension, Query, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::broadcast;
use tokio_stream::wrappers::BroadcastStream;
use tokio_util::sync::CancellationToken;

use crate::ledger::OverviewTodayStats;

use super::AppState;
use super::auth::{json_error, json_with_cors};

pub const MIRA_REPO_URL: &str = "https://github.com/Surfire/Mira";
pub const MIRA_RELEASES_API_URL: &str = "https://api.github.com/repos/Surfire/Mira/releases/latest";
pub const MIRA_RELEASES_PAGE_URL: &str = "https://github.com/Surfire/Mira/releases";
pub const MIRA_SLOGAN_ZH: &str = "用爱与 Gemini 打造";
pub const MIRA_SLOGAN_EN: &str = "Crafted with ♥ and Gemini";
const UPDATE_CHECK_CACHE_TTL: Duration = Duration::from_secs(15 * 60);

#[derive(Debug, Clone, Serialize)]
pub struct UpdateCheckResult {
    pub current: String,
    pub latest: Option<String>,
    pub update_available: bool,
    pub up_to_date: bool,
    pub release_url: String,
    pub release_notes: Option<String>,
    pub status: String,
}

#[derive(Deserialize)]
pub(crate) struct UpdateCheckQuery {
    #[serde(default)]
    force: Option<bool>,
}

#[derive(Deserialize, Default)]
pub(crate) struct RefreshQuery {
    #[serde(default)]
    refresh: Option<String>,
}

impl RefreshQuery {
    pub(super) fn force(&self) -> bool {
        self.refresh
            .as_deref()
            .map(str::trim)
            .is_some_and(|v| matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
    }
}

pub(crate) async fn health_handler(
    State(state): State<Arc<AppState>>,
    Query(q): Query<RefreshQuery>,
    headers: HeaderMap,
) -> Response {
    let snap = state.arbiter.health_snapshot(q.force()).await;
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(snap).unwrap_or_default(),
    )
}

fn loopback_port_from_host(headers: &HeaderMap) -> Option<u16> {
    let raw = headers.get(header::HOST)?.to_str().ok()?.trim();
    if !super::auth::is_loopback_host(raw) {
        return None;
    }
    if let Some(rest) = raw.strip_prefix("[::1]:") {
        return rest.parse::<u16>().ok().filter(|&p| p > 0);
    }
    let (_, port_str) = raw.rsplit_once(':')?;
    port_str.parse::<u16>().ok().filter(|&p| p > 0)
}

/// Unauthenticated, zero-secret loopback discovery contract (`GET /.well-known/mira.json`).
pub(crate) async fn well_known_mira_handler(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let cfg_snap = state.cfg_snapshot();
    let port = loopback_port_from_host(&headers).unwrap_or(if cfg_snap.server.port > 0 {
        cfg_snap.server.port
    } else {
        8003
    });
    let (_, local_ids) = state.arbiter.refresh_models_async(false).await;
    let cloud_providers = crate::nodes::enabled_openai_provider_nodes(&cfg_snap).len();
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "service": "mira",
            "version": env!("CARGO_PKG_VERSION"),
            "openai_base_url": format!("http://127.0.0.1:{port}/v1"),
            "auth_required": !cfg_snap.server.api_key.is_empty(),
            "capabilities": [
                "chat",
                "vision",
                "prefill",
                "vision_cache",
                "asr",
                "asr_stream",
                "tts",
                "images",
                "videos",
                "music"
            ],
            "local_models": local_ids.len(),
            "cloud_providers": cloud_providers,
            "bonjour_service": "_mira._tcp.local."
        }),
    )
}

pub(crate) async fn api_overview(
    Query(q): Query<RefreshQuery>,
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    let cfg_snap = state.cfg_snapshot();
    let telemetry = state.telemetry.display_snapshot(q.force()).await;
    let (bundle, voices) = tokio::join!(
        state.ledger.overview_bundle_async(15),
        state.voice.voice_count()
    );
    let (summary, recent_jobs, today) = match bundle {
        Ok(bundle) => (Some(bundle.summary), bundle.recent_jobs, bundle.today),
        Err(_) => (None, Vec::new(), OverviewTodayStats::default()),
    };
    let active_jobs: Vec<_> = state
        .jobs
        .list_summaries()
        .into_iter()
        .filter(|j| crate::jobs::is_active_status(&j.status))
        .collect();

    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "version": env!("CARGO_PKG_VERSION"),
            "default_locale": cfg_snap.server.default_locale,
            "default_model": state.arbiter.lookup_default_cached(),
            "max_hot": cfg_snap.llm.max_hot,
            "api_key_configured": !cfg_snap.server.api_key.is_empty(),
            "telemetry": telemetry,
            "summary": summary,
            "today": today,
            "active_jobs": active_jobs,
            "recent_jobs": recent_jobs,
            "voices_count": voices.ok(),
        }),
    )
}

pub(crate) async fn api_overview_charts(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    match state.ledger.overview_charts_async().await {
        Ok(charts) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(charts).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

pub(crate) async fn api_version(headers: HeaderMap) -> Response {
    let git_dirty = option_env!("MIRA_GIT_DIRTY").and_then(|value| value.parse::<bool>().ok());
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::json!({
            "name": "Mira",
            "version": env!("CARGO_PKG_VERSION"),
            "slogan_zh": MIRA_SLOGAN_ZH,
            "slogan_en": MIRA_SLOGAN_EN,
            "repo": MIRA_REPO_URL,
            "license": "MIT",
            "git_commit": option_env!("MIRA_GIT_SHA").unwrap_or("unknown"),
            "git_dirty": git_dirty,
            "web_hash": crate::web::web_assets_digest(),
            "build_time": option_env!("MIRA_BUILD_TIME").unwrap_or("unknown"),
        }),
    )
}

pub(crate) async fn api_update_check(
    State(state): State<Arc<AppState>>,
    Query(q): Query<UpdateCheckQuery>,
    headers: HeaderMap,
) -> Response {
    let force = q.force.unwrap_or(false);
    if !force {
        let guard = state.update_cache.read().await;
        if let Some((fetched_at, cached)) = guard.as_ref()
            && fetched_at.elapsed() < UPDATE_CHECK_CACHE_TTL
        {
            return json_with_cors(
                &headers,
                StatusCode::OK,
                serde_json::to_value(cached).unwrap_or_default(),
            );
        }
    }
    let result = check_github_release(None).await;
    if result.status != "check_failed" {
        *state.update_cache.write().await = Some((Instant::now(), result.clone()));
    }
    json_with_cors(
        &headers,
        StatusCode::OK,
        serde_json::to_value(result).unwrap_or_default(),
    )
}

pub(crate) async fn api_telemetry_stream(
    State(state): State<Arc<AppState>>,
    Extension(stop): Extension<CancellationToken>,
) -> Response {
    let rx: broadcast::Receiver<_> = state.telemetry.subscribe();
    let initial = state.telemetry.display_snapshot(false).await;

    let first = futures_util::stream::once(async move {
        let payload = serde_json::to_string(&initial).unwrap_or_default();
        Ok::<Event, Infallible>(Event::default().event("telemetry").data(payload))
    });
    let live = BroadcastStream::new(rx).filter_map(|res| async move {
        match res {
            Ok(snap) => {
                let payload = serde_json::to_string(&snap).ok()?;
                Some(Ok::<Event, Infallible>(
                    Event::default().event("telemetry").data(payload),
                ))
            }
            Err(_) => None,
        }
    });

    Sse::new(first.chain(live).take_until(stop.cancelled_owned()))
        .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
        .into_response()
}

pub(crate) async fn api_ledger_summary(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Response {
    match state.ledger.summary_async().await {
        Ok(summary) => json_with_cors(
            &headers,
            StatusCode::OK,
            serde_json::to_value(summary).unwrap_or_default(),
        ),
        Err(err) => json_error(&headers, StatusCode::INTERNAL_SERVER_ERROR, err.to_string()),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedSemver {
    major: u64,
    minor: u64,
    patch: u64,
    pre: Option<Vec<String>>,
}

fn parse_semver(raw: &str) -> Option<ParsedSemver> {
    let trimmed = raw.trim().trim_start_matches('v').trim_start_matches('V');
    let without_build = trimmed.split('+').next().unwrap_or(trimmed);
    let (core, pre_str) = match without_build.split_once('-') {
        Some((c, p)) => (c, Some(p)),
        None => (without_build, None),
    };
    let mut nums = core.split('.');
    let major = nums.next()?.parse::<u64>().ok()?;
    let minor = nums.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = nums.next().unwrap_or("0").parse::<u64>().ok()?;
    let pre = pre_str
        .filter(|s| !s.is_empty())
        .map(|s| s.split('.').map(|id| id.to_string()).collect());
    Some(ParsedSemver {
        major,
        minor,
        patch,
        pre,
    })
}

fn cmp_prerelease(a: &[String], b: &[String]) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    for (ia, ib) in a.iter().zip(b.iter()) {
        let ord = match (ia.parse::<u64>(), ib.parse::<u64>()) {
            (Ok(na), Ok(nb)) => na.cmp(&nb),
            (Ok(_), Err(_)) => Ordering::Less,
            (Err(_), Ok(_)) => Ordering::Greater,
            (Err(_), Err(_)) => ia.cmp(ib),
        };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.len().cmp(&b.len())
}

pub fn is_newer_version(current: &str, latest: &str) -> bool {
    use std::cmp::Ordering;
    let (Some(cur), Some(lat)) = (parse_semver(current), parse_semver(latest)) else {
        let c = current.trim().trim_start_matches(['v', 'V']);
        let l = latest.trim().trim_start_matches(['v', 'V']);
        return !l.is_empty() && l != c;
    };
    match (cur.major, cur.minor, cur.patch).cmp(&(lat.major, lat.minor, lat.patch)) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match (&cur.pre, &lat.pre) {
            (None, None) => false,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (Some(a), Some(b)) => cmp_prerelease(a, b) == Ordering::Less,
        },
    }
}

fn shared_github_release_client(no_proxy: bool) -> &'static reqwest::Client {
    static DEFAULT_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    static NO_PROXY_CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    let slot = if no_proxy {
        &NO_PROXY_CLIENT
    } else {
        &DEFAULT_CLIENT
    };
    slot.get_or_init(|| {
        let mut builder = reqwest::Client::builder()
            .tcp_nodelay(true)
            .timeout(Duration::from_secs(5))
            .user_agent(concat!("mira/", env!("CARGO_PKG_VERSION")));
        if no_proxy {
            builder = builder.no_proxy();
        }
        builder
            .build()
            .expect("failed to build shared GitHub release HTTP client")
    })
}

pub async fn check_github_release(api_url_override: Option<&str>) -> UpdateCheckResult {
    let current = env!("CARGO_PKG_VERSION").to_string();
    let url = api_url_override.unwrap_or(MIRA_RELEASES_API_URL);
    let client = shared_github_release_client(api_url_override.is_some());

    let resp = match client
        .get(url)
        .header(header::ACCEPT, "application/vnd.github+json")
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            return UpdateCheckResult {
                current,
                latest: None,
                update_available: false,
                up_to_date: false,
                release_url: MIRA_RELEASES_PAGE_URL.to_string(),
                release_notes: Some(format!("network error: {err}")),
                status: "check_failed".to_string(),
            };
        }
    };

    let status_code = resp.status();
    if status_code == StatusCode::NOT_FOUND {
        return UpdateCheckResult {
            current,
            latest: None,
            update_available: false,
            up_to_date: true,
            release_url: MIRA_RELEASES_PAGE_URL.to_string(),
            release_notes: None,
            status: "no_releases".to_string(),
        };
    }
    if !status_code.is_success() {
        return UpdateCheckResult {
            current,
            latest: None,
            update_available: false,
            up_to_date: false,
            release_url: MIRA_RELEASES_PAGE_URL.to_string(),
            release_notes: Some(format!("GitHub API returned HTTP {}", status_code.as_u16())),
            status: "check_failed".to_string(),
        };
    }

    let body: serde_json::Value = match resp.json().await {
        Ok(v) => v,
        Err(err) => {
            return UpdateCheckResult {
                current,
                latest: None,
                update_available: false,
                up_to_date: false,
                release_url: MIRA_RELEASES_PAGE_URL.to_string(),
                release_notes: Some(format!("invalid release JSON: {err}")),
                status: "check_failed".to_string(),
            };
        }
    };

    let raw_tag = body
        .get("tag_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .unwrap_or("");
    let latest_clean = raw_tag.trim_start_matches(['v', 'V']).to_string();
    if latest_clean.is_empty() {
        return UpdateCheckResult {
            current,
            latest: None,
            update_available: false,
            up_to_date: true,
            release_url: MIRA_RELEASES_PAGE_URL.to_string(),
            release_notes: None,
            status: "no_releases".to_string(),
        };
    }

    let release_url = body
        .get("html_url")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(MIRA_RELEASES_PAGE_URL)
        .to_string();
    let release_notes = body
        .get("body")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            if s.chars().count() > 2000 {
                let truncated: String = s.chars().take(2000).collect();
                format!("{truncated}…")
            } else {
                s.to_string()
            }
        });

    let update_available = is_newer_version(&current, &latest_clean);
    UpdateCheckResult {
        current,
        latest: Some(latest_clean),
        update_available,
        up_to_date: !update_available,
        release_url,
        release_notes,
        status: if update_available {
            "update_available".to_string()
        } else {
            "up_to_date".to_string()
        },
    }
}
