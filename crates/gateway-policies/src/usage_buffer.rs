//! Writes usage records in the background so requests never wait for the
//! database.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use async_trait::async_trait;
use gateway_core::{UsageError, UsageQuery, UsageReader, UsageRecord, UsageSink, UsageTotals};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

/// Longest a record waits in memory before it is written.
const FLUSH_INTERVAL: Duration = Duration::from_millis(250);

/// Most records written in one batch (one transaction).
const MAX_BATCH: usize = 256;

/// How long [`BufferedUsageSink::close`] waits for the final write.
const CLOSE_TIMEOUT: Duration = Duration::from_secs(10);

enum Message {
    Record(UsageRecord),
    /// Written once everything queued before it has been stored.
    Flush(oneshot::Sender<()>),
}

/// A [`UsageSink`] that queues records and writes them to `inner` in batches
/// from a background task.
///
/// * `record` never waits for storage: if the queue is full the record is
///   dropped and an error returned (the caller logs it; the user's request is
///   unaffected, as for any usage-recording failure).
/// * [`flush`](Self::flush) waits until everything accepted so far is stored,
///   which lets reports include records written a moment ago.
/// * [`close`](Self::close) writes what is left; call it on shutdown, or
///   queued records are lost.
pub struct BufferedUsageSink {
    tx: Mutex<Option<mpsc::Sender<Message>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    dropped: AtomicU64,
}

impl BufferedUsageSink {
    /// Starts the background writer. `capacity` is how many records may wait.
    pub fn spawn(inner: Arc<dyn UsageSink>, capacity: usize) -> Arc<Self> {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        let worker = tokio::spawn(write_loop(inner, rx));
        Arc::new(Self {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
            dropped: AtomicU64::new(0),
        })
    }

    fn sender(&self) -> Option<mpsc::Sender<Message>> {
        self.tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Waits until every record accepted before this call has been written.
    /// Returns at once if the sink is closed.
    pub async fn flush(&self) {
        let Some(tx) = self.sender() else {
            return;
        };
        let (done_tx, done_rx) = oneshot::channel();
        if tx.send(Message::Flush(done_tx)).await.is_ok() {
            // An error only means the writer has stopped: nothing left to wait for.
            let _ = done_rx.await;
        }
    }

    /// Stops accepting records, writes everything still queued and stops the
    /// background task (waiting a bounded time for the final write).
    pub async fn close(&self) {
        // Dropping the sender lets the writer drain the queue and then exit.
        self.tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(worker) = worker {
            if tokio::time::timeout(CLOSE_TIMEOUT, worker).await.is_err() {
                tracing::warn!("usage writer did not finish in time; some records may be lost");
            }
        }
    }

    /// Records dropped because the queue was full, since startup.
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl UsageSink for BufferedUsageSink {
    async fn record(&self, rec: UsageRecord) -> Result<(), UsageError> {
        let Some(tx) = self.sender() else {
            return Err(UsageError::Storage("usage writer is shut down".into()));
        };
        match tx.try_send(Message::Record(rec)) {
            Ok(()) => Ok(()),
            Err(mpsc::error::TrySendError::Full(_)) => {
                let total = self.dropped.fetch_add(1, Ordering::Relaxed) + 1;
                Err(UsageError::Storage(format!(
                    "usage write queue is full ({total} records dropped so far)"
                )))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(UsageError::Storage("usage writer is shut down".into()))
            }
        }
    }
}

/// The background task: gathers records into batches and stores them.
async fn write_loop(inner: Arc<dyn UsageSink>, mut rx: mpsc::Receiver<Message>) {
    let mut batch: Vec<UsageRecord> = Vec::with_capacity(MAX_BATCH);
    let mut open = true;
    while open {
        // Wait for something to do; an idle writer sleeps here.
        match rx.recv().await {
            None => break,
            Some(Message::Record(rec)) => batch.push(rec),
            Some(Message::Flush(ack)) => {
                write_batch(inner.as_ref(), &mut batch).await;
                let _ = ack.send(());
                continue;
            }
        }
        // Gather more for a short while so bursts become one transaction.
        let deadline = tokio::time::sleep(FLUSH_INTERVAL);
        tokio::pin!(deadline);
        while batch.len() < MAX_BATCH {
            tokio::select! {
                message = rx.recv() => match message {
                    Some(Message::Record(rec)) => batch.push(rec),
                    Some(Message::Flush(ack)) => {
                        write_batch(inner.as_ref(), &mut batch).await;
                        let _ = ack.send(());
                        break;
                    }
                    None => {
                        open = false;
                        break;
                    }
                },
                () = &mut deadline => break,
            }
        }
        write_batch(inner.as_ref(), &mut batch).await;
    }
    // The sender is gone: everything it queued has been received above.
    write_batch(inner.as_ref(), &mut batch).await;
}

/// Stores and clears `batch`. Failure is logged and the records are lost,
/// consistent with usage recording never failing a user's request.
async fn write_batch(inner: &dyn UsageSink, batch: &mut Vec<UsageRecord>) {
    if batch.is_empty() {
        return;
    }
    let records = std::mem::take(batch);
    let count = records.len();
    if let Err(e) = inner.record_batch(records).await {
        tracing::warn!(error = %e, lost = count, "failed to write usage records");
    }
}

/// A [`UsageReader`] that first waits for the buffered writer to catch up, so
/// a report always includes every record accepted before it was asked for.
pub struct FlushBeforeRead {
    sink: Arc<BufferedUsageSink>,
    reader: Arc<dyn UsageReader>,
}

impl FlushBeforeRead {
    /// Wraps `reader` so it reads only after `sink` has flushed.
    pub fn new(sink: Arc<BufferedUsageSink>, reader: Arc<dyn UsageReader>) -> Self {
        Self { sink, reader }
    }
}

#[async_trait]
impl UsageReader for FlushBeforeRead {
    async fn totals(&self, query: &UsageQuery) -> Result<Vec<UsageTotals>, UsageError> {
        self.sink.flush().await;
        self.reader.totals(query).await
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicUsize;

    use chrono::Utc;
    use gateway_core::{ClientId, Usage};

    use super::*;

    fn record(n: u32) -> UsageRecord {
        UsageRecord {
            client: ClientId("c".into()),
            provider: "p".into(),
            model: "m".into(),
            usage: Usage {
                prompt_tokens: n,
                completion_tokens: 0,
            },
            cost_usd: 0.0,
            cache_hit: false,
            latency_ms: 1,
            at: Utc::now(),
        }
    }

    /// Remembers what it is given; can be slowed down or made to fail.
    #[derive(Default)]
    struct MemorySink {
        stored: Mutex<Vec<UsageRecord>>,
        batches: AtomicUsize,
        delay: Duration,
        fail: bool,
    }

    #[async_trait]
    impl UsageSink for MemorySink {
        async fn record(&self, rec: UsageRecord) -> Result<(), UsageError> {
            self.record_batch(vec![rec]).await
        }
        async fn record_batch(&self, recs: Vec<UsageRecord>) -> Result<(), UsageError> {
            tokio::time::sleep(self.delay).await;
            self.batches.fetch_add(1, Ordering::SeqCst);
            if self.fail {
                return Err(UsageError::Storage("disk full".into()));
            }
            self.stored.lock().unwrap().extend(recs);
            Ok(())
        }
    }

    impl MemorySink {
        fn count(&self) -> usize {
            self.stored.lock().unwrap().len()
        }
    }

    #[tokio::test]
    async fn records_reach_the_inner_sink_in_the_background() {
        let inner = Arc::new(MemorySink::default());
        let buffered = BufferedUsageSink::spawn(inner.clone(), 100);
        for n in 0..10 {
            buffered.record(record(n)).await.unwrap();
        }
        buffered.flush().await;
        assert_eq!(inner.count(), 10);
        // Order is preserved.
        let tokens: Vec<u32> = inner
            .stored
            .lock()
            .unwrap()
            .iter()
            .map(|r| r.usage.prompt_tokens)
            .collect();
        assert_eq!(tokens, (0..10).collect::<Vec<_>>());
    }

    #[tokio::test]
    async fn a_burst_is_written_as_few_batches() {
        let inner = Arc::new(MemorySink::default());
        let buffered = BufferedUsageSink::spawn(inner.clone(), 1000);
        for n in 0..200 {
            buffered.record(record(n)).await.unwrap();
        }
        buffered.flush().await;
        assert_eq!(inner.count(), 200);
        assert!(
            inner.batches.load(Ordering::SeqCst) < 20,
            "batched, not one write each"
        );
    }

    #[tokio::test]
    async fn record_does_not_wait_for_a_slow_database() {
        let inner = Arc::new(MemorySink {
            delay: Duration::from_millis(300),
            ..Default::default()
        });
        let buffered = BufferedUsageSink::spawn(inner.clone(), 100);

        let started = std::time::Instant::now();
        for n in 0..20 {
            buffered.record(record(n)).await.unwrap();
        }
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "{:?}",
            started.elapsed()
        );
        buffered.flush().await;
        assert_eq!(inner.count(), 20, "and nothing was lost");
    }

    #[tokio::test]
    async fn a_full_queue_drops_records_without_blocking() {
        let inner = Arc::new(MemorySink {
            delay: Duration::from_millis(400),
            ..Default::default()
        });
        let buffered = BufferedUsageSink::spawn(inner.clone(), 4);
        // Let the writer pick up the first record and get stuck on the slow store.
        buffered.record(record(0)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;

        let started = std::time::Instant::now();
        let mut refused = 0;
        for n in 1..40 {
            if let Err(e) = buffered.record(record(n)).await {
                assert!(e.to_string().contains("queue is full"), "{e}");
                refused += 1;
            }
        }
        assert!(
            started.elapsed() < Duration::from_millis(100),
            "never blocked"
        );
        assert!(refused > 0, "a bounded queue must refuse some");
        assert_eq!(buffered.dropped(), refused);
    }

    #[tokio::test]
    async fn close_writes_everything_still_queued() {
        let inner = Arc::new(MemorySink {
            delay: Duration::from_millis(50),
            ..Default::default()
        });
        let buffered = BufferedUsageSink::spawn(inner.clone(), 100);
        for n in 0..30 {
            buffered.record(record(n)).await.unwrap();
        }
        buffered.close().await; // no flush first: close must drain
        assert_eq!(inner.count(), 30);
    }

    #[tokio::test]
    async fn after_close_records_are_refused_and_flush_returns() {
        let inner = Arc::new(MemorySink::default());
        let buffered = BufferedUsageSink::spawn(inner, 10);
        buffered.close().await;
        let err = buffered.record(record(1)).await.unwrap_err();
        assert!(err.to_string().contains("shut down"), "{err}");
        buffered.flush().await; // must not hang
        buffered.close().await; // idempotent
    }

    #[tokio::test]
    async fn a_failing_store_loses_that_batch_but_the_writer_carries_on() {
        let broken = Arc::new(MemorySink {
            fail: true,
            ..Default::default()
        });
        let buffered = BufferedUsageSink::spawn(broken.clone(), 10);
        buffered.record(record(1)).await.unwrap();
        buffered.flush().await;
        // Still accepting and attempting writes.
        buffered.record(record(2)).await.unwrap();
        buffered.flush().await;
        assert!(broken.batches.load(Ordering::SeqCst) >= 2);
        assert_eq!(broken.count(), 0);
    }

    /// Reports how many records its backing sink holds.
    struct CountingReader(Arc<MemorySink>);
    #[async_trait]
    impl UsageReader for CountingReader {
        async fn totals(&self, _: &UsageQuery) -> Result<Vec<UsageTotals>, UsageError> {
            Ok(vec![UsageTotals {
                client: "c".into(),
                provider: "p".into(),
                model: "m".into(),
                requests: self.0.count() as u64,
                prompt_tokens: 0,
                completion_tokens: 0,
                cost_usd: 0.0,
                cache_hits: 0,
            }])
        }
    }

    #[tokio::test]
    async fn reports_include_records_accepted_a_moment_ago() {
        let inner = Arc::new(MemorySink {
            delay: Duration::from_millis(100),
            ..Default::default()
        });
        let buffered = BufferedUsageSink::spawn(inner.clone(), 100);
        let reader =
            FlushBeforeRead::new(buffered.clone(), Arc::new(CountingReader(inner.clone())));

        for n in 0..7 {
            buffered.record(record(n)).await.unwrap();
        }
        // Without flushing first, this would read before the slow write finished.
        let totals = reader.totals(&UsageQuery::default()).await.unwrap();
        assert_eq!(totals[0].requests, 7);
    }
}
