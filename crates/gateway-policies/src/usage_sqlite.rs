//! SQLite-backed usage storage and reporting.

use std::path::Path;
use std::str::FromStr;

use async_trait::async_trait;
use gateway_core::{UsageError, UsageQuery, UsageReader, UsageRecord, UsageSink, UsageTotals};
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::{Row, SqlitePool};

/// Stores [`UsageRecord`]s in SQLite and aggregates them for reports.
///
/// Implements both [`UsageSink`] and [`UsageReader`].
pub struct SqliteUsageStore {
    pool: SqlitePool,
}

fn storage(err: impl std::fmt::Display) -> UsageError {
    UsageError::Storage(err.to_string())
}

impl SqliteUsageStore {
    /// Opens (creating if needed) the database at `path` and applies migrations.
    ///
    /// # Errors
    /// Returns [`UsageError`] if the file cannot be opened or migrated.
    pub async fn connect(path: &Path) -> Result<Self, UsageError> {
        let options = SqliteConnectOptions::new()
            .filename(path)
            .create_if_missing(true)
            // WAL lets reports read while requests are writing.
            .journal_mode(SqliteJournalMode::Wal);
        let pool = SqlitePoolOptions::new()
            .max_connections(5)
            .connect_with(options)
            .await
            .map_err(storage)?;
        Self::migrated(pool).await
    }

    /// Opens a private in-memory database (for tests).
    ///
    /// # Errors
    /// Returns [`UsageError`] if the database cannot be created or migrated.
    pub async fn in_memory() -> Result<Self, UsageError> {
        let options = SqliteConnectOptions::from_str("sqlite::memory:").map_err(storage)?;
        // Each in-memory connection is its own database, so share exactly one.
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect_with(options)
            .await
            .map_err(storage)?;
        Self::migrated(pool).await
    }

    async fn migrated(pool: SqlitePool) -> Result<Self, UsageError> {
        sqlx::migrate!("./migrations")
            .run(&pool)
            .await
            .map_err(storage)?;
        Ok(Self { pool })
    }
}

/// The statement that stores one usage record.
const INSERT_RECORD: &str = "INSERT INTO usage_records \
     (client, provider, model, prompt_tokens, completion_tokens, \
      cost_usd, cache_hit, latency_ms, at_ms) \
     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)";

fn insert_query(
    rec: &UsageRecord,
) -> sqlx::query::Query<'_, sqlx::Sqlite, sqlx::sqlite::SqliteArguments<'_>> {
    sqlx::query(INSERT_RECORD)
        .bind(&rec.client.0)
        .bind(&rec.provider)
        .bind(&rec.model)
        .bind(i64::from(rec.usage.prompt_tokens))
        .bind(i64::from(rec.usage.completion_tokens))
        .bind(rec.cost_usd)
        .bind(rec.cache_hit)
        // Saturate rather than wrap: a >292M-year latency is nonsense either way.
        .bind(i64::try_from(rec.latency_ms).unwrap_or(i64::MAX))
        .bind(rec.at.timestamp_millis())
}

#[async_trait]
impl UsageSink for SqliteUsageStore {
    async fn record(&self, rec: UsageRecord) -> Result<(), UsageError> {
        insert_query(&rec)
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        Ok(())
    }

    /// One transaction for the whole batch: far fewer disk syncs than one
    /// insert each, and either every record is stored or none is.
    async fn record_batch(&self, recs: Vec<UsageRecord>) -> Result<(), UsageError> {
        let mut tx = self.pool.begin().await.map_err(storage)?;
        for rec in &recs {
            insert_query(rec).execute(&mut *tx).await.map_err(storage)?;
        }
        tx.commit().await.map_err(storage)
    }
}

impl SqliteUsageStore {
    /// Checks that the database can currently be written, by running a write
    /// statement that changes nothing. It fails on a read-only database or one
    /// whose write lock is held elsewhere (it does not notice a full disk,
    /// because nothing is actually written). Cheap enough for a readiness probe.
    ///
    /// This is one autocommit statement, never `BEGIN` + `ROLLBACK`: callers
    /// bound it with a timeout, and cancelling between two statements would
    /// hand a connection with an open write transaction back to the pool,
    /// blocking every other writer. A cancelled single statement leaves nothing
    /// open.
    ///
    /// # Errors
    /// Returns [`UsageError`] describing what is wrong.
    pub async fn ping(&self) -> Result<(), UsageError> {
        sqlx::query("DELETE FROM usage_records WHERE 0")
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        Ok(())
    }

    /// Deletes records older than `cutoff`, returning how many were removed.
    ///
    /// # Errors
    /// Returns [`UsageError`] if the database cannot be written.
    pub async fn prune_older_than(
        &self,
        cutoff: chrono::DateTime<chrono::Utc>,
    ) -> Result<u64, UsageError> {
        let result = sqlx::query("DELETE FROM usage_records WHERE at_ms < ?")
            .bind(cutoff.timestamp_millis())
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        Ok(result.rows_affected())
    }
}

/// How often the retention task looks for old records.
const PRUNE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// Starts a background task that deletes usage older than `retention`: once
/// at startup, then every hour. Failures are logged and retried next time.
///
/// The task ends with the runtime; there is nothing to flush.
pub fn spawn_retention_pruner(
    store: std::sync::Arc<SqliteUsageStore>,
    retention: std::time::Duration,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(PRUNE_INTERVAL);
        loop {
            // The first tick fires immediately, which prunes at startup.
            tick.tick().await;
            let cutoff = chrono::Utc::now()
                - chrono::Duration::from_std(retention).unwrap_or(chrono::Duration::MAX);
            match store.prune_older_than(cutoff).await {
                Ok(0) => tracing::debug!("usage retention: nothing to delete"),
                Ok(removed) => tracing::info!(removed, "usage retention: deleted old records"),
                Err(e) => tracing::warn!(error = %e, "usage retention failed; will retry"),
            }
        }
    })
}

#[async_trait]
impl UsageReader for SqliteUsageStore {
    async fn totals(&self, query: &UsageQuery) -> Result<Vec<UsageTotals>, UsageError> {
        // `?N IS NULL OR ...` makes each filter optional with one fixed statement.
        let rows = sqlx::query(
            "SELECT client, provider, model, \
                    COUNT(*) AS requests, \
                    SUM(prompt_tokens) AS prompt_tokens, \
                    SUM(completion_tokens) AS completion_tokens, \
                    SUM(cost_usd) AS cost_usd, \
                    SUM(cache_hit) AS cache_hits \
             FROM usage_records \
             WHERE (?1 IS NULL OR client = ?1) \
               AND (?2 IS NULL OR at_ms >= ?2) \
               AND (?3 IS NULL OR at_ms < ?3) \
             GROUP BY client, provider, model \
             ORDER BY client, provider, model",
        )
        .bind(query.client.as_deref())
        .bind(query.from.map(|t| t.timestamp_millis()))
        .bind(query.to.map(|t| t.timestamp_millis()))
        .fetch_all(&self.pool)
        .await
        .map_err(storage)?;

        rows.iter()
            .map(|row| {
                Ok(UsageTotals {
                    client: row.try_get("client").map_err(storage)?,
                    provider: row.try_get("provider").map_err(storage)?,
                    model: row.try_get("model").map_err(storage)?,
                    requests: count(row, "requests")?,
                    prompt_tokens: count(row, "prompt_tokens")?,
                    completion_tokens: count(row, "completion_tokens")?,
                    cost_usd: row.try_get("cost_usd").map_err(storage)?,
                    cache_hits: count(row, "cache_hits")?,
                })
            })
            .collect()
    }
}

/// Reads a non-negative integer aggregate column as `u64`.
fn count(row: &sqlx::sqlite::SqliteRow, column: &str) -> Result<u64, UsageError> {
    let value: i64 = row.try_get(column).map_err(storage)?;
    u64::try_from(value).map_err(|_| storage(format!("negative {column} total")))
}

#[cfg(test)]
mod tests {
    use chrono::{DateTime, TimeZone, Utc};
    use gateway_core::{ClientId, Usage};

    use super::*;

    fn at(secs: i64) -> DateTime<Utc> {
        Utc.timestamp_opt(secs, 0).unwrap()
    }

    fn record(client: &str, model: &str, prompt: u32, completion: u32, secs: i64) -> UsageRecord {
        UsageRecord {
            client: ClientId(client.into()),
            provider: "openai".into(),
            model: model.into(),
            usage: Usage {
                prompt_tokens: prompt,
                completion_tokens: completion,
            },
            cost_usd: 0.5,
            cache_hit: false,
            latency_ms: 10,
            at: at(secs),
        }
    }

    async fn store_with_data() -> SqliteUsageStore {
        let store = SqliteUsageStore::in_memory().await.unwrap();
        for rec in [
            record("a", "m1", 10, 1, 100),
            record("a", "m1", 20, 2, 200),
            record("a", "m2", 5, 5, 300),
            record("b", "m1", 7, 7, 400),
        ] {
            store.record(rec).await.unwrap();
        }
        store
    }

    #[tokio::test]
    async fn groups_by_client_provider_and_model() {
        let totals = store_with_data()
            .await
            .totals(&UsageQuery::default())
            .await
            .unwrap();
        assert_eq!(totals.len(), 3);
        let a_m1 = &totals[0];
        assert_eq!((a_m1.client.as_str(), a_m1.model.as_str()), ("a", "m1"));
        assert_eq!(a_m1.requests, 2);
        assert_eq!(a_m1.prompt_tokens, 30);
        assert_eq!(a_m1.completion_tokens, 3);
        assert!((a_m1.cost_usd - 1.0).abs() < 1e-12);
    }

    #[tokio::test]
    async fn filters_by_client() {
        let query = UsageQuery {
            client: Some("b".into()),
            ..Default::default()
        };
        let totals = store_with_data().await.totals(&query).await.unwrap();
        assert_eq!(totals.len(), 1);
        assert_eq!(totals[0].client, "b");
    }

    #[tokio::test]
    async fn time_range_is_from_inclusive_to_exclusive() {
        let query = UsageQuery {
            from: Some(at(200)),
            to: Some(at(400)),
            ..Default::default()
        };
        let totals = store_with_data().await.totals(&query).await.unwrap();
        let tokens: u64 = totals.iter().map(|t| t.prompt_tokens).sum();
        assert_eq!(tokens, 25); // records at 200 and 300; 400 is excluded
    }

    #[tokio::test]
    async fn a_batch_is_stored_together() {
        let store = SqliteUsageStore::in_memory().await.unwrap();
        let batch: Vec<_> = (0..50).map(|i| record("a", "m1", 1, 1, 100 + i)).collect();
        store.record_batch(batch).await.unwrap();
        let totals = store.totals(&UsageQuery::default()).await.unwrap();
        assert_eq!(totals[0].requests, 50);
        assert_eq!(totals[0].prompt_tokens, 50);
    }

    #[tokio::test]
    async fn pruning_deletes_only_records_older_than_the_cutoff() {
        let store = store_with_data().await; // records at 100, 200, 300, 400
        let removed = store.prune_older_than(at(300)).await.unwrap();
        assert_eq!(removed, 2, "the records at 100 and 200");
        let left: u64 = store
            .totals(&UsageQuery::default())
            .await
            .unwrap()
            .iter()
            .map(|t| t.requests)
            .sum();
        assert_eq!(left, 2);
        assert_eq!(
            store.prune_older_than(at(300)).await.unwrap(),
            0,
            "idempotent"
        );
    }

    #[tokio::test]
    async fn ping_succeeds_on_a_healthy_database_and_leaves_it_usable() {
        let store = SqliteUsageStore::in_memory().await.unwrap();
        store.ping().await.unwrap();
        store.ping().await.unwrap();
        // The write lock was released: normal writes still work.
        store.record(record("a", "m", 1, 1, 100)).await.unwrap();
    }

    #[tokio::test]
    async fn ping_changes_nothing() {
        let store = SqliteUsageStore::in_memory().await.unwrap();
        store.record(record("a", "m", 1, 1, 100)).await.unwrap();
        store.ping().await.unwrap();
        let totals = store.totals(&UsageQuery::default()).await.unwrap();
        assert_eq!(totals.iter().map(|t| t.requests).sum::<u64>(), 1);
    }

    #[tokio::test]
    async fn empty_store_has_no_totals() {
        let store = SqliteUsageStore::in_memory().await.unwrap();
        assert!(store
            .totals(&UsageQuery::default())
            .await
            .unwrap()
            .is_empty());
    }
}
