//! Subscription (OAuth) credentials.
//!
//! Subscription accounts authenticate with the same login the provider's own
//! CLI uses. By default the proxy reads that CLI's login file (Claude Code,
//! Codex, Gemini CLI, Copilot), refreshes the access token when it is about
//! to expire and writes the refreshed tokens back *in the same format*, so
//! the CLI and the proxy keep sharing one login. `model-roulette login <id>`
//! (see `crate::login`) creates a separate login file per account instead,
//! which is how you add a second subscription of the same kind.
//!
//! Endpoints and client ids are the ones the official CLIs use.

use std::path::{Path, PathBuf};

use reqwest::header::HeaderMap;
use serde_json::{Value, json};
use tokio::sync::Mutex;

use crate::config::{AccountConfig, Config};
use crate::providers::{AuthMode, OAuthProvider};
use crate::ratelimit::{FailureKind, UpstreamFailure, classify};

pub const CLAUDE_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
pub const CLAUDE_TOKEN_URL: &str = "https://platform.claude.com/v1/oauth/token";
pub const CLAUDE_AUTHORIZE_URL: &str = "https://claude.com/cai/oauth/authorize";
pub const CLAUDE_REDIRECT_URL: &str = "https://platform.claude.com/oauth/code/callback";
pub const CLAUDE_SCOPES: &str = "org:create_api_key user:profile user:inference user:sessions:claude_code user:mcp_servers user:file_upload";
/// Beta flag that makes the Messages API accept OAuth access tokens.
pub const CLAUDE_OAUTH_BETA: &str = "oauth-2025-04-20";
/// Subscription tokens are only served for requests that identify as
/// Claude Code.
pub const CLAUDE_CODE_IDENTITY: &str = "You are Claude Code, Anthropic's official CLI for Claude.";

pub const OPENAI_CLIENT_ID: &str = "app_EMoamEEZ73f0CkXaXp7hrann";
pub const OPENAI_ISSUER: &str = "https://auth.openai.com";
pub const OPENAI_TOKEN_URL: &str = "https://auth.openai.com/oauth/token";

// Google logins use Gemini CLI's installed-app OAuth client. It is not
// bundled here: it is read from a local Gemini CLI install (or the env vars
// below) at runtime; see `google_client`.
pub const GOOGLE_CLIENT_ID_ENV: &str = "MODEL_ROULETTE_GOOGLE_CLIENT_ID";
pub const GOOGLE_CLIENT_SECRET_ENV: &str = "MODEL_ROULETTE_GOOGLE_CLIENT_SECRET";
pub const GOOGLE_AUTH_URL: &str = "https://accounts.google.com/o/oauth2/v2/auth";
pub const GOOGLE_TOKEN_URL: &str = "https://oauth2.googleapis.com/token";
pub const GOOGLE_SCOPES: &str = "https://www.googleapis.com/auth/cloud-platform https://www.googleapis.com/auth/userinfo.email https://www.googleapis.com/auth/userinfo.profile";

pub const GITHUB_CLIENT_ID: &str = "Iv1.b507a08c87ecfe98";
pub const COPILOT_TOKEN_URL: &str = "https://api.github.com/copilot_internal/v2/token";
pub const COPILOT_HEADERS: &[(&str, &str)] = &[
    ("editor-version", "vscode/1.99.3"),
    ("editor-plugin-version", "copilot-chat/0.26.7"),
    ("copilot-integration-id", "vscode-chat"),
    ("user-agent", "GitHubCopilotChat/0.26.7"),
];

/// Refresh this long before expiry. Kept short so that a CLI sharing the
/// same login file normally refreshes first and the proxy just re-reads it.
const REFRESH_MARGIN_MS: i64 = 60_000;

pub fn now_ms() -> i64 {
    chrono::Utc::now().timestamp_millis()
}

/// Tokens as found in a login file, normalized across formats.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stored {
    pub access: Option<String>,
    pub refresh: Option<String>,
    pub expires_at_ms: Option<i64>,
    /// ChatGPT account id (sent as `chatgpt-account-id`).
    pub account_id: Option<String>,
    pub id_token: Option<String>,
}

/// A usable access token.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub access: String,
    pub expires_at_ms: Option<i64>,
    pub account_id: Option<String>,
    /// Copilot: the API endpoint the token is valid for.
    pub api_base: Option<String>,
}

impl Token {
    fn fresh(&self) -> bool {
        self.expires_at_ms
            .map(|e| e - REFRESH_MARGIN_MS > now_ms())
            .unwrap_or(true)
    }
}

impl OAuthProvider {
    pub fn cli_name(self) -> &'static str {
        match self {
            OAuthProvider::Claude => "Claude Code (`claude`, then /login)",
            OAuthProvider::Openai => "Codex (`codex login`)",
            OAuthProvider::Google => "Gemini CLI (`gemini`, Login with Google)",
            OAuthProvider::Github => "GitHub Copilot (VS Code / `copilot` CLI)",
        }
    }
}

/// The login file the provider's own CLI writes.
pub fn default_login_file(p: OAuthProvider) -> Option<PathBuf> {
    let home = dirs::home_dir()?;
    Some(match p {
        OAuthProvider::Claude => std::env::var_os("CLAUDE_CONFIG_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".claude"))
            .join(".credentials.json"),
        OAuthProvider::Openai => std::env::var_os("CODEX_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".codex"))
            .join("auth.json"),
        OAuthProvider::Google => home.join(".gemini").join("oauth_creds.json"),
        OAuthProvider::Github => {
            let base = if cfg!(windows) {
                dirs::data_local_dir().unwrap_or_else(|| home.join("AppData/Local"))
            } else {
                std::env::var_os("XDG_CONFIG_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|| home.join(".config"))
            };
            let dir = base.join("github-copilot");
            let apps = dir.join("apps.json");
            if apps.exists() {
                apps
            } else {
                dir.join("hosts.json")
            }
        }
    })
}

/// Login file written by `model-roulette login <id>`.
pub fn own_login_file(account_id: &str) -> PathBuf {
    Config::default_dir()
        .join("credentials")
        .join(format!("{account_id}.json"))
}

/// Where an account's login lives: explicit `credentials_file`, then the
/// account's own login, then the CLI's login file.
pub fn login_file(cfg: &AccountConfig, p: OAuthProvider) -> PathBuf {
    if let Some(f) = &cfg.credentials_file {
        return expand_home(f);
    }
    let own = own_login_file(&cfg.id);
    if own.exists() {
        return own;
    }
    default_login_file(p).unwrap_or(own)
}

fn expand_home(p: &Path) -> PathBuf {
    if let Ok(rest) = p.strip_prefix("~")
        && let Some(h) = dirs::home_dir()
    {
        return h.join(rest);
    }
    p.to_path_buf()
}

fn s(v: &Value, ptr: &str) -> Option<String> {
    v.pointer(ptr)
        .and_then(Value::as_str)
        .filter(|x| !x.is_empty())
        .map(str::to_string)
}

/// Decode a JWT's claims (no verification: only used to read `exp` and the
/// ChatGPT account id from tokens we obtained ourselves).
pub fn jwt_claims(token: &str) -> Option<Value> {
    use base64::Engine;
    let payload = token.split('.').nth(1)?;
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(payload.trim_end_matches('='))
        .ok()?;
    serde_json::from_slice(&bytes).ok()
}

fn chatgpt_account_id(id_token: Option<&str>, access: Option<&str>) -> Option<String> {
    [id_token, access].into_iter().flatten().find_map(|t| {
        let c = jwt_claims(t)?;
        s(&c, "/https:~1~1api.openai.com~1auth/chatgpt_account_id")
    })
}

/// Read tokens from a login file in the provider's native layout.
pub fn parse(p: OAuthProvider, v: &Value) -> Stored {
    match p {
        OAuthProvider::Claude => Stored {
            access: s(v, "/claudeAiOauth/accessToken"),
            refresh: s(v, "/claudeAiOauth/refreshToken"),
            expires_at_ms: v
                .pointer("/claudeAiOauth/expiresAt")
                .and_then(Value::as_i64),
            ..Default::default()
        },
        OAuthProvider::Openai => {
            let access = s(v, "/tokens/access_token");
            let id_token = s(v, "/tokens/id_token");
            let expires_at_ms = access
                .as_deref()
                .and_then(jwt_claims)
                .and_then(|c| c.get("exp").and_then(Value::as_i64))
                .map(|e| e * 1000);
            Stored {
                account_id: s(v, "/tokens/account_id")
                    .or_else(|| chatgpt_account_id(id_token.as_deref(), access.as_deref())),
                refresh: s(v, "/tokens/refresh_token"),
                access,
                id_token,
                expires_at_ms,
            }
        }
        OAuthProvider::Google => Stored {
            access: s(v, "/access_token"),
            refresh: s(v, "/refresh_token"),
            expires_at_ms: v.get("expiry_date").and_then(Value::as_i64),
            id_token: s(v, "/id_token"),
            ..Default::default()
        },
        OAuthProvider::Github => {
            // apps.json: {"github.com:<client id>": {"oauth_token": ...}},
            // hosts.json: {"github.com": {"oauth_token": ...}}.
            let access = v.as_object().and_then(|o| {
                o.iter()
                    .filter(|(k, _)| k.starts_with("github.com"))
                    .find_map(|(_, x)| s(x, "/oauth_token"))
            });
            Stored {
                access: access.or_else(|| s(v, "/oauth_token")),
                ..Default::default()
            }
        }
    }
}

/// Write tokens into a login document, keeping every other field.
pub fn patch(p: OAuthProvider, doc: &mut Value, t: &Stored) {
    if !doc.is_object() {
        *doc = json!({});
    }
    let set = |obj: &mut Value, key: &str, val: &Option<String>| {
        if let Some(v) = val {
            obj[key] = json!(v);
        }
    };
    match p {
        OAuthProvider::Claude => {
            if !doc["claudeAiOauth"].is_object() {
                doc["claudeAiOauth"] =
                    json!({"scopes": CLAUDE_SCOPES.split(' ').collect::<Vec<_>>()});
            }
            let o = &mut doc["claudeAiOauth"];
            set(o, "accessToken", &t.access);
            set(o, "refreshToken", &t.refresh);
            if let Some(e) = t.expires_at_ms {
                o["expiresAt"] = json!(e);
            }
        }
        OAuthProvider::Openai => {
            if !doc["tokens"].is_object() {
                doc["tokens"] = json!({});
                doc["OPENAI_API_KEY"] = Value::Null;
            }
            let o = &mut doc["tokens"];
            set(o, "access_token", &t.access);
            set(o, "refresh_token", &t.refresh);
            set(o, "id_token", &t.id_token);
            set(o, "account_id", &t.account_id);
            doc["last_refresh"] = json!(chrono::Utc::now().to_rfc3339());
        }
        OAuthProvider::Google => {
            set(doc, "access_token", &t.access);
            set(doc, "refresh_token", &t.refresh);
            set(doc, "id_token", &t.id_token);
            if let Some(e) = t.expires_at_ms {
                doc["expiry_date"] = json!(e);
            }
            doc["token_type"] = json!("Bearer");
            doc["scope"] = json!(GOOGLE_SCOPES);
        }
        OAuthProvider::Github => {
            let key = format!("github.com:{GITHUB_CLIENT_ID}");
            doc[&key] = json!({"oauth_token": t.access, "githubAppId": GITHUB_CLIENT_ID});
        }
    }
}

/// Atomically write a login file readable only by the user.
pub fn write_login_file(path: &Path, doc: &Value) -> std::io::Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(doc).unwrap_or_default())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, path)
}

/// `application/x-www-form-urlencoded` body.
pub fn form(pairs: &[(&str, &str)]) -> String {
    let mut u = reqwest::Url::parse("http://x/").expect("static url");
    u.query_pairs_mut().extend_pairs(pairs);
    u.query().unwrap_or("").to_string()
}

/// Parse a token endpoint response into `Stored`.
pub fn token_response(p: OAuthProvider, v: &Value) -> Stored {
    let access = s(v, "/access_token");
    let id_token = s(v, "/id_token");
    let expires_at_ms = v
        .get("expires_in")
        .and_then(Value::as_i64)
        .map(|secs| now_ms() + secs * 1000)
        .or_else(|| {
            access
                .as_deref()
                .and_then(jwt_claims)
                .and_then(|c| c.get("exp").and_then(Value::as_i64))
                .map(|e| e * 1000)
        });
    Stored {
        account_id: (p == OAuthProvider::Openai)
            .then(|| chatgpt_account_id(id_token.as_deref(), access.as_deref()))
            .flatten(),
        refresh: s(v, "/refresh_token"),
        access,
        id_token,
        expires_at_ms,
    }
}

/// OAuth state for one subscription account.
pub struct OAuth {
    pub provider: OAuthProvider,
    pub account: String,
    /// Explicit `credentials_file`; otherwise resolved on every read so a
    /// `model-roulette login` takes effect without a restart.
    credentials_file: Option<PathBuf>,
    /// Long-lived token from the environment (e.g. `CLAUDE_CODE_OAUTH_TOKEN`
    /// from `claude setup-token`). Never refreshed.
    pub static_token: Option<String>,
    token_url: Option<String>,
    project_cfg: Option<String>,
    cache: Mutex<Option<Token>>,
    /// Access token the upstream rejected with 401; never reused.
    rejected: Mutex<Option<String>>,
    project: Mutex<Option<String>>,
}

impl OAuth {
    /// `None` for API-key accounts.
    pub fn for_account(cfg: &AccountConfig) -> Option<Self> {
        let AuthMode::OAuth(provider) = cfg.provider.auth() else {
            return None;
        };
        let static_token = cfg.resolve_api_key();
        Some(Self {
            provider,
            account: cfg.id.clone(),
            credentials_file: cfg.credentials_file.clone(),
            static_token,
            token_url: cfg.token_url.clone(),
            project_cfg: cfg.project.clone().or_else(|| {
                ["GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_PROJECT_ID"]
                    .iter()
                    .find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty()))
            }),
            cache: Mutex::new(None),
            rejected: Mutex::new(None),
            project: Mutex::new(None),
        })
    }

    /// The login file currently in use.
    pub fn path(&self) -> PathBuf {
        let cfg = AccountConfig {
            id: self.account.clone(),
            credentials_file: self.credentials_file.clone(),
            ..Default::default()
        };
        login_file(&cfg, self.provider)
    }

    /// Whether there is something to log in with.
    pub fn available(&self) -> bool {
        self.static_token.is_some() || self.path().exists()
    }

    /// Human-readable credential source, for `status`.
    pub fn source(&self) -> String {
        if self.static_token.is_some() {
            "token from environment".into()
        } else {
            self.path().display().to_string()
        }
    }

    fn token_url(&self) -> &str {
        if let Some(u) = &self.token_url {
            return u;
        }
        match self.provider {
            OAuthProvider::Claude => CLAUDE_TOKEN_URL,
            OAuthProvider::Openai => OPENAI_TOKEN_URL,
            OAuthProvider::Google => GOOGLE_TOKEN_URL,
            OAuthProvider::Github => COPILOT_TOKEN_URL,
        }
    }

    fn relogin(&self, why: &str) -> UpstreamFailure {
        UpstreamFailure::new(
            FailureKind::AccountError,
            format!(
                "{why}: run `model-roulette login {}` or log in again with {}",
                self.account,
                self.provider.cli_name()
            ),
        )
    }

    /// Forget the cached token after the upstream rejected it.
    pub async fn invalidate(&self) {
        let old = self.cache.lock().await.take();
        if let Some(t) = old {
            *self.rejected.lock().await = Some(t.access);
        }
    }

    fn read(&self) -> Result<(PathBuf, Value, Stored), UpstreamFailure> {
        let path = self.path();
        let text = std::fs::read_to_string(&path)
            .map_err(|e| self.relogin(&format!("no login at {} ({e})", path.display())))?;
        let doc: Value = serde_json::from_str(&text).map_err(|e| {
            self.relogin(&format!("unreadable login file {} ({e})", path.display()))
        })?;
        let stored = parse(self.provider, &doc);
        Ok((path, doc, stored))
    }

    /// A valid access token, refreshing (and persisting) it when needed.
    pub async fn token(&self, http: &reqwest::Client) -> Result<Token, UpstreamFailure> {
        let mut cache = self.cache.lock().await;
        if let Some(t) = cache.as_ref()
            && t.fresh()
        {
            return Ok(t.clone());
        }
        let rejected = self.rejected.lock().await.clone();
        let usable = |access: &str| rejected.as_deref() != Some(access);

        if self.provider == OAuthProvider::Github {
            let gh = match &self.static_token {
                Some(t) => t.clone(),
                None => self
                    .read()?
                    .2
                    .access
                    .ok_or_else(|| self.relogin("no GitHub token in the login file"))?,
            };
            let t = self.copilot_token(http, &gh).await?;
            *cache = Some(t.clone());
            return Ok(t);
        }
        if let Some(st) = &self.static_token {
            if !usable(st) {
                return Err(self.relogin("the token from the environment was rejected"));
            }
            let t = Token {
                access: st.clone(),
                expires_at_ms: None,
                account_id: None,
                api_base: None,
            };
            *cache = Some(t.clone());
            return Ok(t);
        }

        // Re-read the file: the CLI that shares it may have refreshed.
        let (path, mut doc, stored) = self.read()?;
        let candidate = stored.access.as_ref().map(|a| Token {
            access: a.clone(),
            expires_at_ms: stored.expires_at_ms,
            account_id: stored.account_id.clone(),
            api_base: None,
        });
        if let Some(t) = candidate
            && t.fresh()
            && usable(&t.access)
        {
            *cache = Some(t.clone());
            return Ok(t);
        }
        let refresh = stored
            .refresh
            .clone()
            .ok_or_else(|| self.relogin("login expired and there is no refresh token"))?;
        tracing::info!(account = %self.account, "refreshing subscription token");
        let new = self.refresh(http, &refresh).await?;
        let merged = Stored {
            access: new.access.clone(),
            refresh: new.refresh.or(stored.refresh),
            expires_at_ms: new.expires_at_ms,
            account_id: new.account_id.or(stored.account_id),
            id_token: new.id_token.or(stored.id_token),
        };
        patch(self.provider, &mut doc, &merged);
        if let Err(e) = write_login_file(&path, &doc) {
            tracing::warn!(account = %self.account, path = %path.display(), "could not save refreshed login: {e}");
        }
        let t = Token {
            access: merged
                .access
                .ok_or_else(|| self.relogin("token endpoint returned no access token"))?,
            expires_at_ms: merged.expires_at_ms,
            account_id: merged.account_id,
            api_base: None,
        };
        *self.rejected.lock().await = None;
        *cache = Some(t.clone());
        Ok(t)
    }

    async fn refresh(
        &self,
        http: &reqwest::Client,
        refresh: &str,
    ) -> Result<Stored, UpstreamFailure> {
        let url = self.token_url();
        let req = match self.provider {
            OAuthProvider::Claude => http.post(url).json(&json!({
                "grant_type": "refresh_token",
                "refresh_token": refresh,
                "client_id": CLAUDE_CLIENT_ID,
            })),
            OAuthProvider::Openai => http.post(url).json(&json!({
                "client_id": OPENAI_CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": refresh,
                "scope": "openid profile email",
            })),
            OAuthProvider::Google => {
                let (id, secret) = google_client().map_err(|e| self.relogin(&e))?;
                http.post(url)
                    .header("content-type", "application/x-www-form-urlencoded")
                    .body(form(&[
                        ("client_id", id.as_str()),
                        ("client_secret", secret.as_str()),
                        ("refresh_token", refresh),
                        ("grant_type", "refresh_token"),
                    ]))
            }
            OAuthProvider::Github => unreachable!("GitHub tokens are exchanged, not refreshed"),
        };
        let v = self.send_token_request(req).await?;
        Ok(token_response(self.provider, &v))
    }

    async fn send_token_request(
        &self,
        req: reqwest::RequestBuilder,
    ) -> Result<Value, UpstreamFailure> {
        let resp = req
            .header("accept", "application/json")
            .send()
            .await
            .map_err(UpstreamFailure::network)?;
        let status = resp.status().as_u16();
        let headers = resp.headers().clone();
        let text = resp.text().await.unwrap_or_default();
        match status {
            200..=299 => serde_json::from_str(&text).map_err(|e| {
                UpstreamFailure::new(FailureKind::Transient, format!("bad token response: {e}"))
            }),
            400 | 401 | 403 => {
                let mut f = self.relogin("the subscription login was rejected");
                f.status = Some(status);
                Err(f)
            }
            _ => Err(classify(status, &headers, &text)),
        }
    }

    async fn copilot_token(
        &self,
        http: &reqwest::Client,
        github_token: &str,
    ) -> Result<Token, UpstreamFailure> {
        let mut req = http
            .get(self.token_url())
            .header("authorization", format!("token {github_token}"));
        for (k, v) in COPILOT_HEADERS {
            req = req.header(*k, *v);
        }
        let resp = req
            .header("accept", "application/json")
            .send()
            .await
            .map_err(UpstreamFailure::network)?;
        let status = resp.status().as_u16();
        let headers: HeaderMap = resp.headers().clone();
        let text = resp.text().await.unwrap_or_default();
        if matches!(status, 401 | 403 | 404) {
            let mut f = self.relogin(
                "GitHub refused a Copilot token (no Copilot subscription, or the login expired)",
            );
            f.status = Some(status);
            return Err(f);
        }
        if !(200..300).contains(&status) {
            return Err(classify(status, &headers, &text));
        }
        let v: Value = serde_json::from_str(&text).map_err(|e| {
            UpstreamFailure::new(
                FailureKind::Transient,
                format!("bad Copilot token response: {e}"),
            )
        })?;
        Ok(Token {
            access: s(&v, "/token").ok_or_else(|| self.relogin("Copilot returned no token"))?,
            expires_at_ms: v
                .get("expires_at")
                .and_then(Value::as_i64)
                .map(|e| e * 1000),
            account_id: None,
            api_base: s(&v, "/endpoints/api").map(|u| u.trim_end_matches('/').to_string()),
        })
    }

    /// Google Code Assist project for this login: configured, cached, or
    /// discovered via `loadCodeAssist` (onboarding the free tier if needed),
    /// exactly like Gemini CLI does.
    pub async fn project(
        &self,
        http: &reqwest::Client,
        base_url: &str,
        token: &str,
    ) -> Result<String, UpstreamFailure> {
        if let Some(p) = &self.project_cfg {
            return Ok(p.clone());
        }
        let mut cached = self.project.lock().await;
        if let Some(p) = cached.as_ref() {
            return Ok(p.clone());
        }
        let metadata = json!({"ideType": "IDE_UNSPECIFIED", "platform": "PLATFORM_UNSPECIFIED", "pluginType": "GEMINI"});
        let call = |method: &str, body: Value| {
            let url = format!("{base_url}/v1internal:{method}");
            let req = http.post(url).bearer_auth(token).json(&body);
            async move { send_json(req).await }
        };
        let load = call("loadCodeAssist", json!({"metadata": metadata})).await?;
        let project_of = |v: &Value| {
            s(v, "/cloudaicompanionProject").or_else(|| s(v, "/cloudaicompanionProject/id"))
        };
        let found = if load.get("currentTier").is_some() {
            project_of(&load)
        } else {
            let tier = load
                .get("allowedTiers")
                .and_then(Value::as_array)
                .and_then(|ts| {
                    ts.iter()
                        .find(|t| t.get("isDefault").and_then(Value::as_bool) == Some(true))
                })
                .and_then(|t| s(t, "/id"))
                .unwrap_or_else(|| "legacy-tier".into());
            tracing::info!(account = %self.account, tier = %tier, "onboarding Google account to Code Assist");
            let mut op = call("onboardUser", json!({"tierId": tier, "metadata": metadata})).await?;
            for _ in 0..12 {
                if op.get("done").and_then(Value::as_bool) == Some(true) {
                    break;
                }
                let Some(name) = s(&op, "/name") else { break };
                tokio::time::sleep(std::time::Duration::from_secs(5)).await;
                op = send_json(
                    http.get(format!("{base_url}/v1internal/{name}"))
                        .bearer_auth(token),
                )
                .await?;
            }
            op.get("response").and_then(project_of)
        };
        let p = found.ok_or_else(|| {
            UpstreamFailure::new(
                FailureKind::AccountError,
                format!(
                    "this Google account needs a Google Cloud project for Gemini Code Assist: set `project` on account '{}' (or GOOGLE_CLOUD_PROJECT)",
                    self.account
                ),
            )
        })?;
        *cached = Some(p.clone());
        Ok(p)
    }
}

/// Gemini CLI's OAuth client `(id, secret)`: from
/// `MODEL_ROULETTE_GOOGLE_CLIENT_ID`/`_SECRET`, else read out of a locally
/// installed Gemini CLI (npm global or Homebrew).
pub fn google_client() -> Result<(String, String), String> {
    static CACHE: std::sync::OnceLock<Option<(String, String)>> = std::sync::OnceLock::new();
    if let (Ok(id), Ok(secret)) = (
        std::env::var(GOOGLE_CLIENT_ID_ENV),
        std::env::var(GOOGLE_CLIENT_SECRET_ENV),
    ) && !id.is_empty()
        && !secret.is_empty()
    {
        return Ok((id, secret));
    }
    CACHE
        .get_or_init(|| gemini_cli_roots().iter().find_map(|r| scan_for_client(r)))
        .clone()
        .ok_or_else(|| {
            format!(
                "Google login needs Gemini CLI's OAuth client: install Gemini CLI \
                 (npm install -g @google/gemini-cli) or set {GOOGLE_CLIENT_ID_ENV} and {GOOGLE_CLIENT_SECRET_ENV}"
            )
        })
}

fn gemini_cli_roots() -> Vec<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(out) = std::process::Command::new(if cfg!(windows) { "npm.cmd" } else { "npm" })
        .args(["root", "-g"])
        .stderr(std::process::Stdio::null())
        .output()
        && out.status.success()
    {
        roots.push(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()));
    }
    for d in [
        "/usr/local/lib/node_modules",
        "/usr/lib/node_modules",
        "/opt/homebrew/lib/node_modules",
    ] {
        roots.push(PathBuf::from(d));
    }
    if let Some(h) = dirs::home_dir() {
        roots.push(h.join(".npm-global/lib/node_modules"));
        roots.push(h.join("AppData/Roaming/npm/node_modules"));
    }
    for cellar in [
        "/opt/homebrew/Cellar/gemini-cli",
        "/usr/local/Cellar/gemini-cli",
    ] {
        if let Ok(rd) = std::fs::read_dir(cellar) {
            roots.extend(
                rd.flatten()
                    .map(|e| e.path().join("libexec/lib/node_modules")),
            );
        }
    }
    roots
        .into_iter()
        .map(|r| r.join("@google"))
        .filter(|r| r.is_dir())
        .collect()
}

/// Walk Gemini CLI's package files looking for its OAuth client.
fn scan_for_client(root: &Path) -> Option<(String, String)> {
    let mut stack = vec![(root.to_path_buf(), 0usize)];
    let mut files = 0usize;
    while let Some((dir, depth)) = stack.pop() {
        for e in std::fs::read_dir(&dir).ok()?.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if p.is_dir() {
                if depth < 8 && (name.starts_with("gemini-cli") || depth > 0) {
                    stack.push((p, depth + 1));
                }
                continue;
            }
            if !(name.ends_with(".js") || name.ends_with(".mjs")) {
                continue;
            }
            files += 1;
            if files > 5000 {
                return None;
            }
            if let Ok(text) = std::fs::read_to_string(&p)
                && let Some(found) = extract_google_client(&text)
            {
                return Some(found);
            }
        }
    }
    None
}

/// Find a `*.apps.googleusercontent.com` client id and a `GOCSPX-` secret.
pub fn extract_google_client(text: &str) -> Option<(String, String)> {
    let secret_at = text.find("GOCSPX-")?;
    let secret: String = text[secret_at..]
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .collect();
    let suffix = ".apps.googleusercontent.com";
    let end = text.find(suffix)?;
    let start = text[..end]
        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '-'))
        .map(|i| i + 1)
        .unwrap_or(0);
    let id = format!("{}{suffix}", &text[start..end]);
    (secret.len() > 10 && end > start).then_some((id, secret))
}

async fn send_json(req: reqwest::RequestBuilder) -> Result<Value, UpstreamFailure> {
    let resp = req.send().await.map_err(UpstreamFailure::network)?;
    let status = resp.status().as_u16();
    let headers = resp.headers().clone();
    let text = resp.text().await.unwrap_or_default();
    if !(200..300).contains(&status) {
        return Err(classify(status, &headers, &text));
    }
    serde_json::from_str(&text)
        .map_err(|e| UpstreamFailure::new(FailureKind::Transient, format!("bad JSON: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jwt(claims: Value) -> String {
        use base64::Engine;
        let e = base64::engine::general_purpose::URL_SAFE_NO_PAD;
        format!(
            "{}.{}.sig",
            e.encode(b"{\"alg\":\"none\"}"),
            e.encode(claims.to_string())
        )
    }

    #[test]
    fn claude_file_roundtrip() {
        let mut doc = json!({"claudeAiOauth": {"accessToken": "a", "refreshToken": "r", "expiresAt": 5, "subscriptionType": "max"}, "other": 1});
        let st = parse(OAuthProvider::Claude, &doc);
        assert_eq!(st.access.as_deref(), Some("a"));
        assert_eq!(st.expires_at_ms, Some(5));
        patch(
            OAuthProvider::Claude,
            &mut doc,
            &Stored {
                access: Some("b".into()),
                refresh: Some("r2".into()),
                expires_at_ms: Some(9),
                ..Default::default()
            },
        );
        assert_eq!(doc["claudeAiOauth"]["accessToken"], "b");
        assert_eq!(doc["claudeAiOauth"]["subscriptionType"], "max");
        assert_eq!(doc["other"], 1);
    }

    #[test]
    fn codex_file_reads_jwt_expiry_and_account() {
        let access = jwt(json!({"exp": 2_000_000_000i64}));
        let id = jwt(json!({"https://api.openai.com/auth": {"chatgpt_account_id": "acc-1"}}));
        let doc = json!({"OPENAI_API_KEY": null, "tokens": {"access_token": access, "refresh_token": "r", "id_token": id}});
        let st = parse(OAuthProvider::Openai, &doc);
        assert_eq!(st.expires_at_ms, Some(2_000_000_000_000));
        assert_eq!(st.account_id.as_deref(), Some("acc-1"));
    }

    #[test]
    fn gemini_and_github_files() {
        let st = parse(
            OAuthProvider::Google,
            &json!({"access_token": "a", "refresh_token": "r", "expiry_date": 7}),
        );
        assert_eq!(
            (st.access.as_deref(), st.expires_at_ms),
            (Some("a"), Some(7))
        );
        let st = parse(
            OAuthProvider::Github,
            &json!({"github.com:Iv1.x": {"oauth_token": "gho_1", "user": "u"}}),
        );
        assert_eq!(st.access.as_deref(), Some("gho_1"));
        let mut doc = json!({});
        patch(OAuthProvider::Github, &mut doc, &st);
        assert_eq!(
            parse(OAuthProvider::Github, &doc).access.as_deref(),
            Some("gho_1")
        );
    }

    #[test]
    fn extracts_google_client_from_cli_source() {
        let src = "const OAUTH_CLIENT_ID = '123-abc.apps.googleusercontent.com';\n\
                   const OAUTH_CLIENT_SECRET = 'GOCSPX-test_Secret-1';";
        assert_eq!(
            extract_google_client(src),
            Some((
                "123-abc.apps.googleusercontent.com".into(),
                "GOCSPX-test_Secret-1".into()
            ))
        );
        assert_eq!(extract_google_client("nothing here"), None);
    }

    #[test]
    fn form_encoding() {
        assert_eq!(form(&[("a", "x y"), ("b", "1&2")]), "a=x+y&b=1%262");
    }
}
