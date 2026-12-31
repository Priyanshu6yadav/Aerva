//! Asynchronous web search and webpage reading tools.
//!
//! Replaces Python's `ddgs`, `requests`, and `BeautifulSoup` with a pure-Rust,
//! concurrent pipeline built on `reqwest`, `scraper`, and `tokio`:
//! 1. Search DuckDuckGo's HTML endpoint asynchronously.
//! 2. Fetch the top result pages **in parallel** using `futures`/Tokio tasks.
//! 3. Strip `<script>`, `<style>`, and `<noscript>` tags via CSS selectors.
//! 4. Ask the local Qwen model to synthesize a grounded answer with citations.

use std::time::Duration;

use async_trait::async_trait;
use scraper::{Html, Selector};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::task::JoinSet;
use tracing::{info, warn};

use crate::error::{AervaError, Result};
use crate::llm::{ChatMessage, OllamaClient};
use crate::tools::{require_str, Tool, ToolContext, ToolOutput};

/// Browser-like User-Agent header used when reading public webpages.
const USER_AGENT: &str =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36";

/// A single search result returned by DuckDuckGo.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    /// Page title shown in search results.
    pub title: String,
    /// Target URL of the result.
    pub url: String,
    /// Short snippet summary from the search engine.
    pub snippet: String,
}

/// Fetched and cleaned webpage content ready for LLM synthesis.
#[derive(Debug, Clone)]
struct ReadSource {
    title: String,
    url: String,
    content: String,
}

/// Search DuckDuckGo HTML results without requiring an API key.
pub async fn search_duckduckgo(
    http: &reqwest::Client,
    query: &str,
    max_results: usize,
    timeout_secs: u64,
) -> Result<Vec<SearchResult>> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }

    let resp = http
        .get("https://html.duckduckgo.com/html/")
        .query(&[("q", trimmed)])
        .header(reqwest::header::USER_AGENT, USER_AGENT)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .map_err(|e| AervaError::Web(format!("Search request failed: {e}")))?;

    if !resp.status().is_success() {
        return Err(AervaError::Web(format!(
            "Search engine returned HTTP {}",
            resp.status()
        )));
    }

    let html = resp.text().await?;
    Ok(parse_ddg_html(&html, max_results))
}

/// Parse DuckDuckGo HTML search results into structured [`SearchResult`] items.
pub fn parse_ddg_html(html: &str, max_results: usize) -> Vec<SearchResult> {
    let doc = Html::parse_document(html);
    let result_sel = Selector::parse("div.result").expect("valid selector");
    let link_sel = Selector::parse("a.result__a").expect("valid selector");
    let snippet_sel = Selector::parse("a.result__snippet").expect("valid selector");

    let mut out = Vec::new();
    for node in doc.select(&result_sel) {
        if out.len() >= max_results {
            break;
        }
        let Some(link) = node.select(&link_sel).next() else {
            continue;
        };
        let Some(raw_href) = link.value().attr("href") else {
            continue;
        };
        let title = link.text().collect::<Vec<_>>().join(" ").trim().to_string();
        let url = unwrap_ddg_redirect(raw_href);
        let snippet = node
            .select(&snippet_sel)
            .next()
            .map(|n| n.text().collect::<Vec<_>>().join(" ").trim().to_string())
            .unwrap_or_default();

        if !url.is_empty() && !title.is_empty() {
            out.push(SearchResult {
                title,
                url,
                snippet,
            });
        }
    }
    out
}

/// Unwrap DuckDuckGo's `//duckduckgo.com/l/?uddg=<encoded>` redirect links when present.
fn unwrap_ddg_redirect(href: &str) -> String {
    let candidate = if href.starts_with("//") {
        format!("https:{href}")
    } else {
        href.to_string()
    };

    if let Ok(parsed) = url::Url::parse(&candidate) {
        if parsed.host_str().is_some_and(|h| h.contains("duckduckgo.com")) {
            for (k, v) in parsed.query_pairs() {
                if k == "uddg" && !v.is_empty() {
                    return v.into_owned();
                }
            }
        }
    }
    candidate
}

/// Download a webpage and extract clean readable text (capped at `max_chars`).
pub async fn read_webpage(
    http: &reqwest::Client,
    url: &str,
    max_chars: usize,
    timeout_secs: u64,
) -> Result<String> {
    let resp = http
        .get(url)
        .header(reqwest::header::USER_AGENT, USER_AGENT)
        .timeout(Duration::from_secs(timeout_secs))
        .send()
        .await
        .map_err(|e| AervaError::Web(format!("Failed to fetch {url}: {e}")))?;

    if !resp.status().is_success() {
        return Err(AervaError::Web(format!(
            "HTTP {} while reading {url}",
            resp.status()
        )));
    }

    let html = resp.text().await?;
    Ok(extract_readable_text(&html, max_chars))
}

/// Strip non-content elements (`script`, `style`, `noscript`) and normalize whitespace.
pub fn extract_readable_text(html: &str, max_chars: usize) -> String {
    let doc = Html::parse_document(html);
    let skip_tags = ["script", "style", "noscript", "svg"];

    let mut text = String::new();
    for node in doc.root_element().descendants() {
        if let Some(el) = node.value().as_element() {
            if skip_tags.contains(&el.name()) {
                continue;
            }
        }
        if let Some(t) = node.value().as_text() {
            // Skip text nodes whose ancestor is a script/style/noscript/svg element.
            let inside_skipped = node.ancestors().any(|anc| {
                anc.value()
                    .as_element()
                    .is_some_and(|e| skip_tags.contains(&e.name()))
            });
            if inside_skipped {
                continue;
            }
            let chunk = t.text.trim();
            if !chunk.is_empty() {
                if !text.is_empty() {
                    text.push(' ');
                }
                text.push_str(chunk);
            }
        }
    }

    // Truncate cleanly on a UTF-8 character boundary.
    if text.chars().count() > max_chars {
        text.chars().take(max_chars).collect()
    } else {
        text
    }
}

/// Full concurrent web-research pipeline:
/// Search -> fetch top pages in parallel -> synthesize grounded answer with Qwen.
pub async fn research_web(
    http: &reqwest::Client,
    llm: &OllamaClient,
    query: &str,
    max_results: usize,
    max_pages: usize,
    max_chars_per_page: usize,
    timeout_secs: u64,
) -> Result<String> {
    let results = search_duckduckgo(http, query, max_results, timeout_secs).await?;
    if results.is_empty() {
        return Ok("I couldn't find any web results for that question.".to_string());
    }

    // Fetch up to `max_pages` webpages concurrently with Tokio JoinSet.
    let mut join_set = JoinSet::new();
    for (idx, result) in results.into_iter().take(max_pages).enumerate() {
        info!(source = idx + 1, title = %result.title, "Reading web source");
        let client = http.clone();
        join_set.spawn(async move {
            let content = read_webpage(&client, &result.url, max_chars_per_page, timeout_secs).await;
            (idx, result, content)
        });
    }

    let mut collected: Vec<(usize, ReadSource)> = Vec::new();
    while let Some(joined) = join_set.join_next().await {
        match joined {
            Ok((idx, result, Ok(content))) if !content.is_empty() => {
                collected.push((
                    idx,
                    ReadSource {
                        title: result.title,
                        url: result.url,
                        content,
                    },
                ));
            }
            Ok((_, result, Err(err))) => {
                warn!(url = %result.url, error = %err, "Skipping unreadable webpage");
            }
            _ => {}
        }
    }

    if collected.is_empty() {
        return Ok("I found search results, but I couldn't read the webpages.".to_string());
    }

    // Preserve search ranking order for deterministic prompts.
    collected.sort_by_key(|(idx, _)| *idx);
    let sources: Vec<ReadSource> = collected.into_iter().map(|(_, s)| s).collect();

    let mut context = String::new();
    for (i, src) in sources.iter().enumerate() {
        context.push_str(&format!(
            "\nSOURCE {}\nTitle: {}\nURL: {}\nContent:\n{}\n",
            i + 1,
            src.title,
            src.url,
            src.content
        ));
    }

    let prompt = format!(
        "You are Aerva, a local AI research assistant.\n\n\
         Answer the user's question using ONLY the webpage content below.\n\n\
         USER QUESTION:\n{query}\n\n\
         WEB RESEARCH:\n{context}\n\n\
         RULES:\n\
         1. Use only information supported by the sources.\n\
         2. Do not invent facts.\n\
         3. Combine information from multiple sources when useful.\n\
         4. If sources disagree, mention the disagreement.\n\
         5. Give a concise but useful answer.\n\
         6. Mention source names when appropriate.\n\
         7. If information is insufficient, say so clearly."
    );

    let answer = llm
        .chat(&[
            ChatMessage::system("You are Aerva, a local AI research assistant."),
            ChatMessage::user(prompt),
        ])
        .await?;

    let mut output = format!("{answer}\n\nSources:\n");
    for (i, src) in sources.iter().enumerate() {
        output.push_str(&format!("{}. {}\n   {}\n", i + 1, src.title, src.url));
    }

    Ok(output)
}

/// Tool that performs full concurrent web research and returns a cited answer.
pub struct SearchWebTool;

#[async_trait]
impl Tool for SearchWebTool {
    fn name(&self) -> &'static str {
        "search_web"
    }

    fn description(&self) -> &'static str {
        "Search the web, read top pages concurrently, and summarize with citations."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"query": "string"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let query = require_str(self.name(), args, "query")?;
        let web = &ctx.config.web;
        let summary = research_web(
            &ctx.http,
            &ctx.llm,
            query,
            web.max_search_results,
            web.max_pages_to_read,
            web.max_chars_per_page,
            web.request_timeout_secs,
        )
        .await?;
        Ok(ToolOutput::direct(summary))
    }
}

/// Tool that fetches and extracts clean text from a single URL.
pub struct ReadWebpageTool;

#[async_trait]
impl Tool for ReadWebpageTool {
    fn name(&self) -> &'static str {
        "read_webpage"
    }

    fn description(&self) -> &'static str {
        "Download a webpage and extract its readable plain text."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"url": "https://example.com"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let url = require_str(self.name(), args, "url")?;
        let parsed = crate::tools::system::validate_url(url, &ctx.config.safety.allowed_url_schemes)?;
        let text = read_webpage(
            &ctx.http,
            parsed.as_str(),
            ctx.config.web.max_chars_per_page,
            ctx.config.web.request_timeout_secs,
        )
        .await?;
        Ok(ToolOutput::observation(text))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_clean_text_without_scripts_or_styles() {
        let html = r#"
            <html>
              <head><style>body { color: red; }</style></head>
              <body>
                <script>console.log("secret")</script>
                <h1>Hello Aerva</h1>
                <p>Rust is fast and safe.</p>
                <noscript>Enable JS</noscript>
              </body>
            </html>
        "#;
        let text = extract_readable_text(html, 500);
        assert!(text.contains("Hello Aerva"));
        assert!(text.contains("Rust is fast and safe."));
        assert!(!text.contains("console.log"));
        assert!(!text.contains("color: red"));
        assert!(!text.contains("Enable JS"));
    }

    #[test]
    fn unwraps_duckduckgo_redirect_urls() {
        let wrapped = "//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.rust-lang.org%2F&rut=abc";
        assert_eq!(unwrap_ddg_redirect(wrapped), "https://www.rust-lang.org/");
    }

    #[test]
    fn parses_ddg_html_results() {
        let html = r#"
            <div class="result">
              <a class="result__a" href="https://www.rust-lang.org/">Rust Programming Language</a>
              <a class="result__snippet">A language empowering everyone to build reliable software.</a>
            </div>
        "#;
        let results = parse_ddg_html(html, 5);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].title, "Rust Programming Language");
        assert_eq!(results[0].url, "https://www.rust-lang.org/");
    }
}
