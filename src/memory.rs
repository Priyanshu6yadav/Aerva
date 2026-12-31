//! Lightweight persistent JSON memory store for Aerva.
//!
//! Stores user preferences, notes, and facts learned during autonomous tasks
//! in `~/.aerva/memory.json`. Uses atomic write-then-rename semantics so a sudden
//! shutdown never corrupts the file.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::error::{AervaError, Result};

/// A single persistent memory entry saved by Aerva.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    /// Stored value or fact.
    pub value: String,
    /// UTC timestamp when the entry was last updated.
    pub updated_at: DateTime<Utc>,
}

/// On-disk JSON structure for the memory file.
#[derive(Debug, Default, Serialize, Deserialize)]
struct MemoryFile {
    entries: BTreeMap<String, MemoryEntry>,
}

/// Thread-safe, persistent key-value memory store.
#[derive(Debug)]
pub struct MemoryStore {
    path: PathBuf,
    data: RwLock<MemoryFile>,
}

impl MemoryStore {
    /// Open an existing memory file or initialize an empty in-memory store.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self> {
        let path = path.into();
        let data = if path.is_file() {
            let raw = std::fs::read_to_string(&path)?;
            serde_json::from_str::<MemoryFile>(&raw).map_err(|e| {
                AervaError::Memory(format!(
                    "Failed to parse memory file {}: {e}",
                    path.display()
                ))
            })?
        } else {
            MemoryFile::default()
        };

        Ok(Self {
            path,
            data: RwLock::new(data),
        })
    }

    /// Return the path to the backing JSON file.
    #[allow(dead_code)]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Store or update a named memory entry and flush it atomically to disk.
    pub async fn remember(&self, key: impl Into<String>, value: impl Into<String>) -> Result<()> {
        let normalized_key = key.into().trim().to_ascii_lowercase();
        if normalized_key.is_empty() {
            return Err(AervaError::Memory("Memory key cannot be empty.".to_string()));
        }

        let entry = MemoryEntry {
            value: value.into().trim().to_string(),
            updated_at: Utc::now(),
        };

        let snapshot = {
            let mut guard = self.data.write().await;
            guard.entries.insert(normalized_key, entry);
            serde_json::to_vec_pretty(&*guard)?
        };

        self.write_atomic(&snapshot).await
    }

    /// Recall a specific memory entry by key (case-insensitive).
    pub async fn recall(&self, key: &str) -> Option<MemoryEntry> {
        let normalized = key.trim().to_ascii_lowercase();
        let guard = self.data.read().await;
        guard.entries.get(&normalized).cloned()
    }

    /// Search memory entries whose key or value contains `query` (case-insensitive).
    pub async fn search(&self, query: &str) -> Vec<(String, MemoryEntry)> {
        let needle = query.trim().to_ascii_lowercase();
        let guard = self.data.read().await;
        guard
            .entries
            .iter()
            .filter(|(k, v)| {
                needle.is_empty()
                    || k.contains(&needle)
                    || v.value.to_ascii_lowercase().contains(&needle)
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// Return a concise summary of stored facts for injection into the agent prompt.
    pub async fn format_for_prompt(&self, max_items: usize) -> String {
        let guard = self.data.read().await;
        if guard.entries.is_empty() {
            return String::new();
        }
        guard
            .entries
            .iter()
            .take(max_items)
            .map(|(k, v)| format!("- {k}: {}", v.value))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Atomically write bytes to disk using a temporary sibling file and rename.
    async fn write_atomic(&self, bytes: &[u8]) -> Result<()> {
        if let Some(parent) = self.path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let tmp_path = self.path.with_extension("json.tmp");
        tokio::fs::write(&tmp_path, bytes).await?;
        tokio::fs::rename(&tmp_path, &self.path).await?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn remember_and_recall_persists_to_disk() {
        let dir = tempdir().expect("tempdir");
        let file = dir.path().join("memory.json");

        {
            let store = MemoryStore::open(&file).expect("open store");
            store.remember("Owner", "Priyanshu").await.expect("save");
            let entry = store.recall("owner").await.expect("recall");
            assert_eq!(entry.value, "Priyanshu");
        }

        // Reopen from disk to verify persistence.
        let reloaded = MemoryStore::open(&file).expect("reopen store");
        let matches = reloaded.search("priy").await;
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].0, "owner");
    }
}
