//! `model-roulette login <account>`: sign a subscription account in with
//! the same OAuth flow its official CLI uses, and store the login in that
//! CLI's file format at `~/.model-roulette/credentials/<id>.json` (or the
//! account's `credentials_file`).
//!
//! * Claude: PKCE; the browser shows a code to paste back.
//! * ChatGPT: PKCE with a callback on localhost:1455 (as Codex).
//! * Google: PKCE with a loopback callback (as Gemini CLI).
//! * GitHub Copilot: device flow (enter a code on github.com).
//!
//! On a machine without a browser, open the printed URL elsewhere and paste
//! the final URL (or code) back into the terminal.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, anyhow, bail};
use base64::Engine;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};

use crate::auth::{self, Stored};
use crate::config::AccountConfig;
use crate::providers::{AuthMode, OAuthProvider};

pub struct Pkce {
    pub verifier: String,
    pub challenge: String,
}

pub fn pkce() -> Pkce {
    let verifier = format!(
        "{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    );
    let challenge = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .encode(Sha256::digest(verifier.as_bytes()));
    Pkce {
        verifier,
        challenge,
    }
}

/// Where `login` stores an account's tokens.
pub fn destination(cfg: &AccountConfig) -> PathBuf {
    match &cfg.credentials_file {
        Some(p) => {
            if let Ok(rest) = p.strip_prefix("~")
                && let Some(h) = dirs::home_dir()
            {
                h.join(rest)
            } else {
                p.clone()
            }
        }
        None => auth::own_login_file(&cfg.id),
    }
}

pub async fn login(cfg: &AccountConfig, open_browser: bool) -> Result<PathBuf> {
    let AuthMode::OAuth(provider) = cfg.provider.auth() else {
        bail!(
            "account '{}' (provider {}) uses an API key, not a login; set api_key_env instead",
            cfg.id,
            cfg.provider.as_str()
        );
    };
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(60))
        .build()?;
    let stored = match provider {
        OAuthProvider::Claude => claude(&http, cfg, open_browser).await?,
        OAuthProvider::Openai => openai(&http, cfg, open_browser).await?,
        OAuthProvider::Google => google(&http, cfg, open_browser).await?,
        OAuthProvider::Github => github(&http, cfg).await?,
    };
    let path = destination(cfg);
    let mut doc = std::fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .unwrap_or_else(|| json!({}));
    auth::patch(provider, &mut doc, &stored);
    auth::write_login_file(&path, &doc).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

fn open_url(url: &str) {
    let cmds: &[&[&str]] = if cfg!(target_os = "macos") {
        &[&["open"]]
    } else if cfg!(windows) {
        &[&["cmd", "/C", "start", ""]]
    } else {
        &[&["xdg-open"], &["wslview"]]
    };
    for c in cmds {
        let ok = std::process::Command::new(c[0])
            .args(&c[1..])
            .arg(url)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .is_ok();
        if ok {
            return;
        }
    }
}

fn show(url: &str, open_browser: bool) {
    eprintln!("\nOpen this URL to sign in:\n\n  {url}\n");
    if open_browser {
        open_url(url);
    }
}

/// Extract `(code, state)` from a pasted redirect URL, a `code#state`
/// string, or a bare code.
pub fn parse_pasted(input: &str) -> Option<(String, Option<String>)> {
    let input = input.trim();
    if input.is_empty() {
        return None;
    }
    if input.contains("code=") {
        let query = input.split_once('?').map(|(_, q)| q).unwrap_or(input);
        let url = reqwest::Url::parse(&format!("http://x/?{query}")).ok()?;
        let get = |k: &str| {
            url.query_pairs()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.into_owned())
        };
        return get("code").map(|c| (c, get("state")));
    }
    match input.split_once('#') {
        Some((c, s)) => Some((c.to_string(), Some(s.to_string()))),
        None => Some((input.to_string(), None)),
    }
}

/// Wait for the OAuth redirect on `listener` (if any) or a pasted code on
/// stdin, whichever comes first.
async fn wait_for_code(
    listener: Option<tokio::net::TcpListener>,
    expected_state: &str,
    prompt: &str,
) -> Result<String> {
    eprintln!("{prompt}");
    let from_stdin = async {
        let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();
        loop {
            match lines.next_line().await {
                Ok(Some(l)) => {
                    if let Some(p) = parse_pasted(&l) {
                        return Ok::<_, anyhow::Error>(p);
                    }
                }
                Ok(None) => return Err(anyhow!("no code entered")),
                Err(e) => return Err(e.into()),
            }
        }
    };
    let from_browser = async {
        let Some(l) = listener else {
            return std::future::pending().await;
        };
        loop {
            let (mut sock, _) = l.accept().await?;
            let mut buf = vec![0u8; 8192];
            let n = sock.read(&mut buf).await.unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let target = req.split_whitespace().nth(1).unwrap_or("").to_string();
            let parsed = parse_pasted(&target);
            let body = if parsed.is_some() {
                "Signed in. You can close this tab and return to the terminal."
            } else {
                "Waiting for sign-in..."
            };
            let _ = sock
                .write_all(
                    format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: text/plain\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .await;
            if let Some(p) = parsed {
                return Ok::<_, anyhow::Error>(p);
            }
        }
    };
    let (code, state) = tokio::select! {
        r = from_stdin => r?,
        r = from_browser => r?,
    };
    if let Some(s) = state
        && s != expected_state
    {
        bail!("OAuth state mismatch; start the login again");
    }
    Ok(code)
}

async fn token_request(req: reqwest::RequestBuilder) -> Result<Value> {
    let resp = req.header("accept", "application/json").send().await?;
    let status = resp.status();
    let text = resp.text().await.unwrap_or_default();
    if !status.is_success() {
        bail!("token exchange failed (HTTP {status}): {text}");
    }
    Ok(serde_json::from_str(&text)?)
}

async fn claude(http: &reqwest::Client, cfg: &AccountConfig, open: bool) -> Result<Stored> {
    let p = pkce();
    let state = uuid::Uuid::new_v4().simple().to_string();
    let url = reqwest::Url::parse_with_params(
        auth::CLAUDE_AUTHORIZE_URL,
        &[
            ("code", "true"),
            ("client_id", auth::CLAUDE_CLIENT_ID),
            ("response_type", "code"),
            ("redirect_uri", auth::CLAUDE_REDIRECT_URL),
            ("scope", auth::CLAUDE_SCOPES),
            ("code_challenge", &p.challenge),
            ("code_challenge_method", "S256"),
            ("state", &state),
        ],
    )?;
    show(url.as_str(), open);
    let code = wait_for_code(
        None,
        &state,
        "Sign in with the Claude account (Pro/Max) and paste the code shown here:",
    )
    .await?;
    let v = token_request(
        http.post(cfg.token_url.as_deref().unwrap_or(auth::CLAUDE_TOKEN_URL))
            .json(&json!({
                "grant_type": "authorization_code",
                "code": code,
                "redirect_uri": auth::CLAUDE_REDIRECT_URL,
                "client_id": auth::CLAUDE_CLIENT_ID,
                "code_verifier": p.verifier,
                "state": state,
            })),
    )
    .await?;
    Ok(auth::token_response(OAuthProvider::Claude, &v))
}

async fn openai(http: &reqwest::Client, cfg: &AccountConfig, open: bool) -> Result<Stored> {
    let p = pkce();
    let state = uuid::Uuid::new_v4().simple().to_string();
    let redirect = "http://localhost:1455/auth/callback";
    let listener = tokio::net::TcpListener::bind("127.0.0.1:1455").await.ok();
    if listener.is_none() {
        eprintln!(
            "(port 1455 is busy - is `codex login` running? You can still paste the final URL.)"
        );
    }
    let url = reqwest::Url::parse_with_params(
        &format!("{}/oauth/authorize", auth::OPENAI_ISSUER),
        &[
            ("response_type", "code"),
            ("client_id", auth::OPENAI_CLIENT_ID),
            ("redirect_uri", redirect),
            ("scope", "openid profile email offline_access"),
            ("code_challenge", &p.challenge),
            ("code_challenge_method", "S256"),
            ("id_token_add_organizations", "true"),
            ("codex_cli_simplified_flow", "true"),
            ("state", &state),
            ("originator", "codex_cli_rs"),
        ],
    )?;
    show(url.as_str(), open);
    let code = wait_for_code(
        listener,
        &state,
        "Sign in with the ChatGPT account. Waiting for the browser... \
         (no browser here? paste the URL you were redirected to)",
    )
    .await?;
    let v = token_request(
        http.post(cfg.token_url.as_deref().unwrap_or(auth::OPENAI_TOKEN_URL))
            .header("content-type", "application/x-www-form-urlencoded")
            .body(auth::form(&[
                ("grant_type", "authorization_code"),
                ("code", &code),
                ("redirect_uri", redirect),
                ("client_id", auth::OPENAI_CLIENT_ID),
                ("code_verifier", &p.verifier),
            ])),
    )
    .await?;
    let st = auth::token_response(OAuthProvider::Openai, &v);
    if st.account_id.is_none() {
        eprintln!("warning: the login has no ChatGPT workspace; requests may be refused");
    }
    Ok(st)
}

async fn google(http: &reqwest::Client, cfg: &AccountConfig, open: bool) -> Result<Stored> {
    let (client_id, client_secret) = auth::google_client().map_err(|e| anyhow!(e))?;
    let p = pkce();
    let state = uuid::Uuid::new_v4().simple().to_string();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
    let port = listener.local_addr()?.port();
    let redirect = format!("http://127.0.0.1:{port}/oauth2callback");
    let url = reqwest::Url::parse_with_params(
        auth::GOOGLE_AUTH_URL,
        &[
            ("client_id", client_id.as_str()),
            ("redirect_uri", redirect.as_str()),
            ("response_type", "code"),
            ("scope", auth::GOOGLE_SCOPES),
            ("access_type", "offline"),
            ("prompt", "consent"),
            ("code_challenge", &p.challenge),
            ("code_challenge_method", "S256"),
            ("state", &state),
        ],
    )?;
    show(url.as_str(), open);
    let code = wait_for_code(
        Some(listener),
        &state,
        "Sign in with the Google account. Waiting for the browser... \
         (no browser here? paste the URL you were redirected to)",
    )
    .await?;
    let v = token_request(
        http.post(cfg.token_url.as_deref().unwrap_or(auth::GOOGLE_TOKEN_URL))
            .header("content-type", "application/x-www-form-urlencoded")
            .body(auth::form(&[
                ("client_id", &client_id),
                ("client_secret", &client_secret),
                ("code", &code),
                ("code_verifier", &p.verifier),
                ("grant_type", "authorization_code"),
                ("redirect_uri", &redirect),
            ])),
    )
    .await?;
    Ok(auth::token_response(OAuthProvider::Google, &v))
}

async fn github(http: &reqwest::Client, _cfg: &AccountConfig) -> Result<Stored> {
    let v = token_request(
        http.post("https://github.com/login/device/code")
            .header("content-type", "application/x-www-form-urlencoded")
            .body(auth::form(&[
                ("client_id", auth::GITHUB_CLIENT_ID),
                ("scope", "read:user"),
            ])),
    )
    .await?;
    let device = v["device_code"]
        .as_str()
        .context("GitHub returned no device code")?;
    let mut interval = v["interval"].as_u64().unwrap_or(5).max(1);
    eprintln!(
        "\nOpen {} and enter the code:  {}\n",
        v["verification_uri"]
            .as_str()
            .unwrap_or("https://github.com/login/device"),
        v["user_code"].as_str().unwrap_or("?")
    );
    let deadline =
        std::time::Instant::now() + Duration::from_secs(v["expires_in"].as_u64().unwrap_or(900));
    while std::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_secs(interval)).await;
        let r = token_request(
            http.post("https://github.com/login/oauth/access_token")
                .header("content-type", "application/x-www-form-urlencoded")
                .body(auth::form(&[
                    ("client_id", auth::GITHUB_CLIENT_ID),
                    ("device_code", device),
                    ("grant_type", "urn:ietf:params:oauth:grant-type:device_code"),
                ])),
        )
        .await?;
        if let Some(t) = r["access_token"].as_str() {
            return Ok(Stored {
                access: Some(t.to_string()),
                ..Default::default()
            });
        }
        match r["error"].as_str() {
            Some("authorization_pending") => {}
            Some("slow_down") => interval += 5,
            Some(e) => bail!(
                "GitHub login failed: {e} {}",
                r["error_description"].as_str().unwrap_or("")
            ),
            None => bail!("unexpected GitHub response: {r}"),
        }
    }
    bail!("GitHub login timed out")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pasted_codes() {
        assert_eq!(
            parse_pasted("abc#st"),
            Some(("abc".into(), Some("st".into())))
        );
        assert_eq!(
            parse_pasted("http://localhost:1455/auth/callback?code=c%2B1&state=s"),
            Some(("c+1".into(), Some("s".into())))
        );
        assert_eq!(
            parse_pasted("/oauth2callback?state=s&code=z"),
            Some(("z".into(), Some("s".into())))
        );
        assert_eq!(parse_pasted("  plain "), Some(("plain".into(), None)));
        assert_eq!(parse_pasted(""), None);
    }

    #[test]
    fn pkce_challenge_is_sha256() {
        let p = pkce();
        assert_eq!(p.verifier.len(), 64);
        assert_eq!(p.challenge.len(), 43);
    }
}
