//! Screen capture and local OCR with normalized bounding boxes.
//!
//! On **macOS (Mac mini M4)**:
//! - Screen capture invokes the native `screencapture -x <output.png>` command (silent).
//! - OCR runs Apple's on-device **Vision framework** (`VNRecognizeTextRequest`) via a
//!   tiny inline Swift script (zero Python/PyObjC fragility, full Neural Engine acceleration),
//!   returning structured JSON containing each recognized text element and its normalized
//!   `[0.0, 1.0]` bounding box.
//! - If `swift` is unavailable, Aerva automatically falls back to `tesseract` when installed.

use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::process::Command;

use crate::error::{AervaError, Result};
use crate::tools::{Tool, ToolContext, ToolOutput};

/// Normalized bounding box (`0.0..=1.0`) returned by Apple Vision OCR.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BoundingBox {
    /// Horizontal origin from the left edge.
    pub x: f64,
    /// Vertical origin from the bottom edge (Vision coordinate space).
    pub y: f64,
    /// Relative width of the detected text element.
    pub width: f64,
    /// Relative height of the detected text element.
    pub height: f64,
}

/// Single OCR text observation paired with its screen coordinates.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct OcrElement {
    /// Recognized text string.
    pub text: String,
    /// Normalized screen-space bounding box.
    pub bounding_box: BoundingBox,
}

/// Swift helper executed via `swift -` on macOS to access `VNRecognizeTextRequest`
/// directly with zero PyObjC/ObjC wrapper issues.
#[cfg(target_os = "macos")]
const APPLE_VISION_SWIFT_SCRIPT: &str = r#"
import Foundation
import Vision
import AppKit

let args = CommandLine.arguments
guard args.count >= 2 else { exit(2) }
let path = args[1]
guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { exit(3) }

var output: [[String: Any]] = []
let request = VNRecognizeTextRequest { req, err in
    guard err == nil, let observations = req.results as? [VNRecognizedTextObservation] else { return }
    for obs in observations {
        guard let candidate = obs.topCandidates(1).first else { continue }
        let box = obs.boundingBox
        output.append([
            "text": candidate.string,
            "bounding_box": [
                "x": Double(box.origin.x),
                "y": Double(box.origin.y),
                "width": Double(box.size.width),
                "height": Double(box.size.height)
            ]
        ])
    }
}
request.recognitionLevel = .accurate

let handler = VNImageRequestHandler(data: data, options: [:])
do {
    try handler.perform([request])
    let json = try JSONSerialization.data(withJSONObject: output, options: [])
    if let s = String(data: json, encoding: .utf8) {
        print(s)
    }
} catch {
    exit(4)
}
"#;

/// Capture the current macOS display silently into `output_path`.
pub async fn capture_screen(output_path: &Path) -> Result<PathBuf> {
    if let Some(parent) = output_path.parent() {
        tokio::fs::create_dir_all(parent).await?;
    }

    if cfg!(target_os = "macos") {
        let output = Command::new("screencapture")
            .arg("-x")
            .arg(output_path)
            .output()
            .await?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(AervaError::Tool {
                tool: "capture_screen".to_string(),
                message: format!("screencapture failed: {stderr}"),
            });
        }
        Ok(output_path.to_path_buf())
    } else {
        Err(AervaError::Tool {
            tool: "capture_screen".to_string(),
            message: "Screen capture uses macOS `screencapture` and requires macOS.".to_string(),
        })
    }
}

/// Extract text and normalized bounding boxes from an image file locally.
pub async fn extract_text_from_image(image_path: &Path) -> Result<Vec<OcrElement>> {
    if !image_path.is_file() {
        return Err(AervaError::Tool {
            tool: "screen_ocr".to_string(),
            message: format!("Image not found: {}", image_path.display()),
        });
    }

    #[cfg(target_os = "macos")]
    {
        if let Ok(elements) = run_apple_vision_ocr(image_path).await {
            return Ok(elements);
        }
    }

    // Cross-platform fallback if Tesseract CLI is installed.
    run_tesseract_ocr(image_path).await
}

#[cfg(target_os = "macos")]
async fn run_apple_vision_ocr(image_path: &Path) -> Result<Vec<OcrElement>> {
    use tokio::io::AsyncWriteExt;

    let mut child = Command::new("swift")
        .arg("-")
        .arg(image_path)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(APPLE_VISION_SWIFT_SCRIPT.as_bytes()).await?;
    }

    let output = child.wait_with_output().await?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AervaError::Tool {
            tool: "screen_ocr".to_string(),
            message: format!("Apple Vision OCR failed: {}", stderr.trim()),
        });
    }

    let elements: Vec<OcrElement> = serde_json::from_slice(&output.stdout)?;
    Ok(elements)
}

async fn run_tesseract_ocr(image_path: &Path) -> Result<Vec<OcrElement>> {
    let output = Command::new("tesseract")
        .arg(image_path)
        .arg("stdout")
        .output()
        .await
        .map_err(|_| AervaError::Tool {
            tool: "screen_ocr".to_string(),
            message: "No local OCR backend found (Apple Vision on macOS or `tesseract` CLI)."
                .to_string(),
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AervaError::Tool {
            tool: "screen_ocr".to_string(),
            message: format!("tesseract failed: {}", stderr.trim()),
        });
    }

    let text = String::from_utf8_lossy(&output.stdout);
    let elements = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|line| OcrElement {
            text: line.to_string(),
            bounding_box: BoundingBox {
                x: 0.0,
                y: 0.0,
                width: 1.0,
                height: 0.0,
            },
        })
        .collect();

    Ok(elements)
}

/// Format OCR elements concisely for LLM or terminal display.
pub fn format_ocr_elements(elements: &[OcrElement]) -> String {
    if elements.is_empty() {
        return "No text detected on screen.".to_string();
    }
    elements
        .iter()
        .map(|el| {
            format!(
                "\"{}\" (x={:.3}, y={:.3}, w={:.3}, h={:.3})",
                el.text,
                el.bounding_box.x,
                el.bounding_box.y,
                el.bounding_box.width,
                el.bounding_box.height
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Tool that captures a silent screenshot on macOS.
pub struct CaptureScreenTool;

#[async_trait]
impl Tool for CaptureScreenTool {
    fn name(&self) -> &'static str {
        "capture_screen"
    }

    fn description(&self) -> &'static str {
        "Capture a silent screenshot of the current macOS screen."
    }

    fn parameters_hint(&self) -> &'static str {
        "{}"
    }

    async fn execute(&self, ctx: &ToolContext, _args: &Value) -> Result<ToolOutput> {
        let path = capture_screen(&ctx.config.screenshot_path()).await?;
        Ok(ToolOutput::observation(format!(
            "Screenshot saved to {}",
            path.display()
        )))
    }
}

/// Tool that captures (if needed) and runs local OCR with bounding boxes.
pub struct ScreenOcrTool;

#[async_trait]
impl Tool for ScreenOcrTool {
    fn name(&self) -> &'static str {
        "screen_ocr"
    }

    fn description(&self) -> &'static str {
        "Extract visible text and bounding boxes from a screenshot using local Vision OCR."
    }

    fn parameters_hint(&self) -> &'static str {
        r#"{"path": "optional image path; captures screen if omitted"}"#
    }

    async fn execute(&self, ctx: &ToolContext, args: &Value) -> Result<ToolOutput> {
        let image_path = if let Some(custom) = args.get("path").and_then(Value::as_str) {
            PathBuf::from(custom)
        } else {
            let default_path = ctx.config.screenshot_path();
            if cfg!(target_os = "macos") {
                capture_screen(&default_path).await?
            } else {
                default_path
            }
        };

        let elements = extract_text_from_image(&image_path).await?;
        Ok(ToolOutput::observation(format_ocr_elements(&elements)))
    }
}
