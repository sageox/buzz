use std::collections::HashMap;

use chrono::{DateTime, Utc};
use futures_util::FutureExt as _;
use sqlx::{Acquire, PgPool, Row};
use tracing::{debug, instrument, warn};
use uuid::Uuid;

use buzz_core::CommunityId;

use crate::{
    action::AuditAction,
    entry::{AuditEntry, NewAuditEntry},
    error::AuditError,
    hash::{compute_hash, to_storage_precision},
};

/// The `created_at` stamped on a new entry.
///
/// Reduced to the precision Postgres round-trips before it is hashed — see
/// [`to_storage_precision`]. Split out from [`AuditService::log_inner`] so the
/// invariant is testable without a database.
fn log_timestamp() -> DateTime<Utc> {
    to_storage_precision(Utc::now())
}

/// Builds the next entry of a community's chain from its current head.
///
/// The single source of the chain rules (seq = head + 1, `prev_hash` = head
/// hash, hash over the entry), shared by [`AuditService::log`] and
/// [`AuditService::log_batch`] so the two can never write different chains.
fn chain_entry(
    head: Option<(i64, Vec<u8>)>,
    entry: NewAuditEntry,
    created_at: DateTime<Utc>,
) -> Result<AuditEntry, AuditError> {
    let (prev_seq, prev_hash) = match head {
        Some((seq, hash)) => (seq, Some(hash)),
        None => (0, None), // community's first entry
    };

    let mut audit_entry = AuditEntry {
        // The stored row keys on the raw UUID; the typed `CommunityId` on the
        // input is the provenance fence, dereferenced here at the DB boundary.
        community_id: *entry.community_id.as_uuid(),
        seq: prev_seq + 1,
        hash: Vec::new(),
        prev_hash,
        action: entry.action,
        actor_pubkey: entry.actor_pubkey,
        object_id: entry.object_id,
        detail: entry.detail,
        created_at,
    };
    audit_entry.hash = compute_hash(&audit_entry)?.to_vec();
    Ok(audit_entry)
}

/// Per-community advisory lock key. Derived in Postgres from the community UUID
/// so two communities never serialize each other's audit writes (which would be
/// both a throughput bottleneck and a cross-tenant timing oracle). The lock is
/// taken with `pg_advisory_lock(hashtextextended(...))` — see [`AuditService::log`].
const AUDIT_LOCK_NAMESPACE: &str = "buzz_audit:";

/// Append-only, per-community hash-chain audit log backed by Postgres.
///
/// Each community has an independent chain keyed `(community_id, seq)`. Writes
/// for one community are serialized by a per-community advisory lock so the chain
/// stays consistent across relay processes; different communities proceed in
/// parallel.
pub struct AuditService {
    pool: PgPool,
}

impl AuditService {
    /// Creates a new `AuditService` using the given connection pool.
    pub fn new(pool: PgPool) -> Self {
        Self { pool }
    }

    /// Append a new entry to the calling community's chain.
    ///
    /// Serialized per-community via `pg_advisory_lock`. Postgres advisory locks
    /// are session-scoped, so we acquire before the transaction and release
    /// after commit (or on any error path).
    #[instrument(skip(self, entry), fields(action = %entry.action))]
    pub async fn log(&self, entry: NewAuditEntry) -> Result<AuditEntry, AuditError> {
        let mut conn = self.pool.acquire().await?;

        // Per-community advisory lock: hash the namespaced community id to an
        // i64 lock key inside Postgres. Communities lock independently.
        let lock_key = format!("{AUDIT_LOCK_NAMESPACE}{}", entry.community_id);
        sqlx::query("SELECT pg_advisory_lock(hashtextextended($1, 0))")
            .bind(&lock_key)
            .execute(&mut *conn)
            .await?;

        // Run the chain append and release the lock regardless of outcome.
        // catch_unwind so a panic still releases the lock before the connection
        // returns to the pool.
        let result = std::panic::AssertUnwindSafe(self.log_inner(&mut conn, entry))
            .catch_unwind()
            .await;

        let _ = sqlx::query("SELECT pg_advisory_unlock(hashtextextended($1, 0))")
            .bind(&lock_key)
            .execute(&mut *conn)
            .await;

        match result {
            Ok(inner_result) => inner_result,
            Err(panic_payload) => std::panic::resume_unwind(panic_payload),
        }
    }

    async fn log_inner(
        &self,
        conn: &mut sqlx::pool::PoolConnection<sqlx::Postgres>,
        entry: NewAuditEntry,
    ) -> Result<AuditEntry, AuditError> {
        let mut tx = conn.begin().await?;

        let community_id = *entry.community_id.as_uuid();

        // Head of THIS community's chain — scoped by community_id.
        let head = sqlx::query(
            "SELECT seq, hash FROM audit_log
             WHERE community_id = $1
             ORDER BY seq DESC LIMIT 1",
        )
        .bind(community_id)
        .fetch_optional(&mut *tx)
        .await?
        .map(|row| (row.get::<i64, _>("seq"), row.get::<Vec<u8>, _>("hash")));

        let audit_entry = chain_entry(head, entry, log_timestamp())?;
        let seq = audit_entry.seq;

        debug!(seq, "writing audit entry");

        sqlx::query(
            r#"
            INSERT INTO audit_log
                (community_id, seq, hash, prev_hash, action, actor_pubkey, object_id, detail, created_at)
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            "#,
        )
        .bind(audit_entry.community_id)
        .bind(audit_entry.seq)
        .bind(&audit_entry.hash)
        .bind(audit_entry.prev_hash.as_deref())
        .bind(audit_entry.action.as_str())
        .bind(audit_entry.actor_pubkey.as_deref())
        .bind(audit_entry.object_id.as_deref())
        .bind(&audit_entry.detail)
        .bind(audit_entry.created_at)
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;

        Ok(audit_entry)
    }

    /// Append several entries in one transaction, with the same chain
    /// `entries.iter().map(log)` would write: per community, arrival order,
    /// consecutive `seq`, each `prev_hash` the previous entry's hash.
    ///
    /// Each involved community's advisory lock is taken once (in a fixed order,
    /// so two batchers cannot deadlock) and its chain head is read once; the
    /// hashes are chained in memory and all rows go in with one `INSERT`.
    /// `pg_advisory_xact_lock` and the session-level `pg_advisory_lock` used by
    /// [`AuditService::log`] share one lock space, so single and batched
    /// writers (on any relay process) still exclude each other.
    ///
    /// Returns one result per input, in input order. If the batch transaction
    /// fails, nothing from it is kept and each entry is retried alone through
    /// [`AuditService::log`], so one bad entry cannot lose its neighbors.
    #[instrument(skip(self, entries), fields(batch = entries.len()))]
    pub async fn log_batch(
        &self,
        entries: Vec<NewAuditEntry>,
    ) -> Vec<Result<AuditEntry, AuditError>> {
        if entries.len() <= 1 {
            return self.log_each(entries).await;
        }
        match self.log_batch_inner(&entries).await {
            Ok(written) => written.into_iter().map(Ok).collect(),
            Err(e) => {
                warn!(
                    batch = entries.len(),
                    "audit batch failed, writing entries one at a time: {e}"
                );
                self.log_each(entries).await
            }
        }
    }

    async fn log_each(&self, entries: Vec<NewAuditEntry>) -> Vec<Result<AuditEntry, AuditError>> {
        let mut results = Vec::with_capacity(entries.len());
        for entry in entries {
            results.push(self.log(entry).await);
        }
        results
    }

    async fn log_batch_inner(
        &self,
        entries: &[NewAuditEntry],
    ) -> Result<Vec<AuditEntry>, AuditError> {
        let mut tx = self.pool.begin().await?;

        // Lock each community once, always in the same (sorted) order. The
        // lock key text is built exactly as in `log`.
        let mut lock_keys: Vec<String> = entries
            .iter()
            .map(|e| format!("{AUDIT_LOCK_NAMESPACE}{}", e.community_id))
            .collect();
        lock_keys.sort_unstable();
        lock_keys.dedup();
        for lock_key in &lock_keys {
            sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
                .bind(lock_key)
                .execute(&mut *tx)
                .await?;
        }

        // Every community's chain head in one round trip.
        let mut communities: Vec<Uuid> =
            entries.iter().map(|e| *e.community_id.as_uuid()).collect();
        communities.sort_unstable();
        communities.dedup();
        let mut heads: HashMap<Uuid, (i64, Vec<u8>)> = sqlx::query(
            "SELECT c AS community_id, h.seq, h.hash
             FROM unnest($1::uuid[]) AS c,
                  LATERAL (SELECT seq, hash FROM audit_log
                           WHERE community_id = c
                           ORDER BY seq DESC LIMIT 1) h",
        )
        .bind(&communities)
        .fetch_all(&mut *tx)
        .await?
        .iter()
        .map(|row| {
            (
                row.get::<Uuid, _>("community_id"),
                (row.get::<i64, _>("seq"), row.get::<Vec<u8>, _>("hash")),
            )
        })
        .collect();

        // Chain in arrival order; each community's head advances as we go.
        let mut written: Vec<AuditEntry> = Vec::with_capacity(entries.len());
        for entry in entries {
            let head = heads.remove(entry.community_id.as_uuid());
            let audit_entry = chain_entry(head, entry.clone(), log_timestamp())?;
            heads.insert(
                audit_entry.community_id,
                (audit_entry.seq, audit_entry.hash.clone()),
            );
            written.push(audit_entry);
        }

        debug!(count = written.len(), "writing audit batch");

        sqlx::query(
            r#"
            INSERT INTO audit_log
                (community_id, seq, hash, prev_hash, action, actor_pubkey, object_id, detail, created_at)
            SELECT * FROM UNNEST(
                $1::uuid[], $2::bigint[], $3::bytea[], $4::bytea[], $5::varchar[],
                $6::bytea[], $7::text[], $8::jsonb[], $9::timestamptz[]
            )
            "#,
        )
        .bind(written.iter().map(|e| e.community_id).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.seq).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.hash.clone()).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.prev_hash.clone()).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.action.as_str()).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.actor_pubkey.clone()).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.object_id.clone()).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.detail.clone()).collect::<Vec<_>>())
        .bind(written.iter().map(|e| e.created_at).collect::<Vec<_>>())
        .execute(&mut *tx)
        .await?;

        tx.commit().await?;

        Ok(written)
    }

    /// Verify the hash chain for one community over `[from_seq, to_seq]`.
    ///
    /// Reads exactly that community's chain — it can never observe another
    /// community's entries or head. Returns `Ok(false)` if the range is empty,
    /// `Ok(true)` if the segment is internally consistent.
    #[instrument(skip(self))]
    pub async fn verify_chain(
        &self,
        community: CommunityId,
        from_seq: i64,
        to_seq: i64,
    ) -> Result<bool, AuditError> {
        let rows = sqlx::query(
            r#"
            SELECT community_id, seq, hash, prev_hash, action, actor_pubkey,
                   object_id, detail, created_at
            FROM audit_log
            WHERE community_id = $1 AND seq BETWEEN $2 AND $3
            ORDER BY seq ASC
            "#,
        )
        .bind(community.as_uuid())
        .bind(from_seq)
        .bind(to_seq)
        .fetch_all(&self.pool)
        .await?;

        if rows.is_empty() {
            return Ok(false);
        }

        let mut expected_prev: Option<Vec<u8>> = None;

        for row in &rows {
            let entry = row_to_audit_entry(row)?;

            if let Some(ref expected) = expected_prev {
                // The previous entry's hash must equal this entry's prev_hash.
                if entry.prev_hash.as_deref() != Some(expected.as_slice()) {
                    return Err(AuditError::ChainViolation { seq: entry.seq });
                }
            }

            let computed = compute_hash(&entry)?;
            if computed.as_slice() != entry.hash.as_slice() {
                return Err(AuditError::HashMismatch { seq: entry.seq });
            }

            expected_prev = Some(entry.hash);
        }

        Ok(true)
    }

    /// Returns up to `limit` entries from one community's chain starting at
    /// `from_seq`, ordered by sequence number. Scoped to `community` — never
    /// returns another community's rows.
    #[instrument(skip(self))]
    pub async fn get_entries(
        &self,
        community: CommunityId,
        from_seq: i64,
        limit: i64,
    ) -> Result<Vec<AuditEntry>, AuditError> {
        let rows = sqlx::query(
            r#"
            SELECT community_id, seq, hash, prev_hash, action, actor_pubkey,
                   object_id, detail, created_at
            FROM audit_log
            WHERE community_id = $1 AND seq >= $2
            ORDER BY seq ASC
            LIMIT $3
            "#,
        )
        .bind(community.as_uuid())
        .bind(from_seq)
        .bind(limit)
        .fetch_all(&self.pool)
        .await?;

        rows.iter().map(row_to_audit_entry).collect()
    }
}

fn row_to_audit_entry(row: &sqlx::postgres::PgRow) -> Result<AuditEntry, AuditError> {
    let action_str: String = row.get("action");
    let action: AuditAction = action_str.parse().map_err(|_| {
        warn!("unknown action in audit log");
        AuditError::UnknownAction
    })?;

    Ok(AuditEntry {
        community_id: row.get::<Uuid, _>("community_id"),
        seq: row.get("seq"),
        hash: row.get("hash"),
        prev_hash: row.get("prev_hash"),
        action,
        actor_pubkey: row.get("actor_pubkey"),
        object_id: row.get("object_id"),
        detail: row.get("detail"),
        created_at: row.get("created_at"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::action::AuditAction;
    use crate::entry::NewAuditEntry;
    use chrono::SubsecRound;
    use std::sync::OnceLock;
    use tokio::sync::Mutex;
    use uuid::Uuid;

    // The per-community advisory lock means different communities don't contend,
    // but tests share one table; serialize them so seq assertions are stable.
    static DB_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    fn db_lock() -> &'static Mutex<()> {
        DB_LOCK.get_or_init(|| Mutex::new(()))
    }

    async fn test_pool() -> Option<PgPool> {
        let url = std::env::var("DATABASE_URL")
            .unwrap_or_else(|_| "postgres://buzz:buzz_dev@localhost:5432/buzz".into());
        PgPool::connect(&url).await.ok()
    }

    /// Runs without Postgres, so a regression here is caught by `just
    /// test-unit` rather than only by the `#[ignore]` chain tests below.
    #[test]
    fn log_timestamp_carries_no_sub_microsecond_digits() {
        let ts = log_timestamp();
        assert_eq!(
            ts,
            ts.trunc_subsecs(6),
            "created_at is hashed and then stored in a TIMESTAMPTZ column; \
             sub-microsecond digits make every entry fail verify_chain"
        );
    }

    /// A `community_id` known to exist in `communities` (FK target). Inserts a
    /// throwaway community row with a unique host and returns its id.
    async fn make_community(pool: &PgPool) -> Uuid {
        let id = Uuid::new_v4();
        let host = format!("test-{id}.example");
        sqlx::query("INSERT INTO communities (id, host) VALUES ($1, $2)")
            .bind(id)
            .bind(host)
            .execute(pool)
            .await
            .expect("insert test community");
        id
    }

    fn new_entry(community_id: Uuid, action: AuditAction) -> NewAuditEntry {
        NewAuditEntry {
            community_id: CommunityId::from_uuid(community_id),
            action,
            actor_pubkey: Some(vec![0xab; 32]),
            object_id: Some(format!("obj_{}", Uuid::new_v4())),
            detail: serde_json::json!({"test": true}),
        }
    }

    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn community_chain_starts_at_seq_1_with_null_prev() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let c = make_community(&pool).await;

        let e = svc
            .log(new_entry(c, AuditAction::EventCreated))
            .await
            .unwrap();
        assert_eq!(e.seq, 1, "first entry in a community starts at seq 1");
        assert!(e.prev_hash.is_none(), "genesis entry has NULL prev_hash");
        assert_eq!(e.hash.len(), 32);
        assert_eq!(e.community_id, c);
    }

    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn chain_links_within_one_community() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let c = make_community(&pool).await;

        let e1 = svc
            .log(new_entry(c, AuditAction::EventCreated))
            .await
            .unwrap();
        let e2 = svc
            .log(new_entry(c, AuditAction::ChannelCreated))
            .await
            .unwrap();
        let e3 = svc
            .log(new_entry(c, AuditAction::MemberAdded))
            .await
            .unwrap();

        assert_eq!(e1.seq, 1);
        assert_eq!(e2.seq, 2);
        assert_eq!(e3.seq, 3);
        assert!(e1.prev_hash.is_none());
        assert_eq!(e2.prev_hash.as_deref(), Some(e1.hash.as_slice()));
        assert_eq!(e3.prev_hash.as_deref(), Some(e2.hash.as_slice()));
        assert!(svc
            .verify_chain(CommunityId::from_uuid(c), 1, 3)
            .await
            .unwrap());
    }

    /// THE isolation property: two communities keep independent chains. Each
    /// starts at seq 1; interleaving writes does not link them; verifying one
    /// never traverses the other.
    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn chains_are_independent_per_community() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let a = make_community(&pool).await;
        let b = make_community(&pool).await;

        // Interleave A and B writes.
        let a1 = svc
            .log(new_entry(a, AuditAction::EventCreated))
            .await
            .unwrap();
        let b1 = svc
            .log(new_entry(b, AuditAction::EventCreated))
            .await
            .unwrap();
        let a2 = svc
            .log(new_entry(a, AuditAction::ChannelCreated))
            .await
            .unwrap();
        let b2 = svc
            .log(new_entry(b, AuditAction::ChannelCreated))
            .await
            .unwrap();

        // Each community's seq is independent and starts at 1.
        assert_eq!((a1.seq, a2.seq), (1, 2));
        assert_eq!((b1.seq, b2.seq), (1, 2));

        // A's chain links only within A; B's only within B. A2 must NOT chain to
        // B1 even though B1 was written between A1 and A2.
        assert_eq!(a2.prev_hash.as_deref(), Some(a1.hash.as_slice()));
        assert_eq!(b2.prev_hash.as_deref(), Some(b1.hash.as_slice()));
        assert_ne!(a2.prev_hash, b1.prev_hash);

        // Verifying A's chain traverses only A; same for B.
        assert!(svc
            .verify_chain(CommunityId::from_uuid(a), 1, 2)
            .await
            .unwrap());
        assert!(svc
            .verify_chain(CommunityId::from_uuid(b), 1, 2)
            .await
            .unwrap());

        // get_entries scoped to A returns only A's rows.
        let a_rows = svc
            .get_entries(CommunityId::from_uuid(a), 1, 100)
            .await
            .unwrap();
        assert!(
            a_rows.iter().all(|e| e.community_id == a),
            "A read leaked another community"
        );
        assert_eq!(a_rows.len(), 2);
    }

    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn verify_detects_tampering_within_a_community() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let c = make_community(&pool).await;

        svc.log(new_entry(c, AuditAction::EventCreated))
            .await
            .unwrap();
        let e2 = svc
            .log(new_entry(c, AuditAction::EventDeleted))
            .await
            .unwrap();
        svc.log(new_entry(c, AuditAction::ChannelDeleted))
            .await
            .unwrap();

        // Tamper with e2's stored actor_pubkey.
        let tampered: Vec<u8> = vec![0xff; 32];
        sqlx::query("UPDATE audit_log SET actor_pubkey = $1 WHERE community_id = $2 AND seq = $3")
            .bind(tampered)
            .bind(c)
            .bind(e2.seq)
            .execute(&pool)
            .await
            .unwrap();

        let r = svc.verify_chain(CommunityId::from_uuid(c), 1, 3).await;
        assert!(matches!(r, Err(AuditError::HashMismatch { seq }) if seq == e2.seq));
    }

    /// A row forged with another community's id cannot pass verification against
    /// the chain it was stamped for, because community_id is hashed in. (Models
    /// "a row can't be replayed across chains and still verify".)
    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn cross_community_row_does_not_verify() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let a = make_community(&pool).await;
        let b = make_community(&pool).await;

        let a1 = svc
            .log(new_entry(a, AuditAction::EventCreated))
            .await
            .unwrap();

        // Forge: copy A's seq-1 row's hash into B's chain at seq 1.
        sqlx::query(
            "INSERT INTO audit_log (community_id, seq, hash, prev_hash, action, actor_pubkey, object_id, detail, created_at)
             VALUES ($1, 1, $2, NULL, $3, $4, $5, $6, NOW())",
        )
        .bind(b)
        .bind(&a1.hash) // A's hash, which was computed over community_id = A
        .bind(a1.action.as_str())
        .bind(a1.actor_pubkey.as_deref())
        .bind(a1.object_id.as_deref())
        .bind(&a1.detail)
        .execute(&pool)
        .await
        .unwrap();

        // Verifying B's chain recomputes the hash with community_id = B, which
        // won't match A's stored hash → HashMismatch. The forge is rejected.
        let r = svc.verify_chain(CommunityId::from_uuid(b), 1, 1).await;
        assert!(matches!(r, Err(AuditError::HashMismatch { seq: 1 })));
    }

    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn verify_empty_range_is_false() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let c = make_community(&pool).await;
        // No entries for this fresh community.
        assert!(!svc
            .verify_chain(CommunityId::from_uuid(c), 1, 100)
            .await
            .unwrap());
    }

    /// Runs without Postgres: the shared chaining step links seq and hashes.
    #[test]
    fn chain_entry_links_seq_and_prev_hash() {
        let c = Uuid::new_v4();
        let ts = log_timestamp();
        let e1 = chain_entry(None, new_entry(c, AuditAction::EventCreated), ts).unwrap();
        let e2 = chain_entry(
            Some((e1.seq, e1.hash.clone())),
            new_entry(c, AuditAction::EventCreated),
            ts,
        )
        .unwrap();
        assert_eq!((e1.seq, e2.seq), (1, 2));
        assert!(e1.prev_hash.is_none());
        assert_eq!(e2.prev_hash.as_deref(), Some(e1.hash.as_slice()));
        assert_eq!(e2.hash, compute_hash(&e2).unwrap().to_vec());
    }

    /// The same inputs written one at a time (communities `s`) and as one batch
    /// (communities `b`) give the same chain shape, and both verify.
    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn batch_writes_the_same_chain_as_single_writes() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let (s0, s1) = (make_community(&pool).await, make_community(&pool).await);
        let (b0, b1) = (make_community(&pool).await, make_community(&pool).await);

        // Start both pairs from a non-empty chain so the head read is covered.
        for c in [s0, s1, b0, b1] {
            svc.log(new_entry(c, AuditAction::ChannelCreated))
                .await
                .unwrap();
        }

        // Interleaved arrival order across two communities.
        let order = [0usize, 1, 0, 0, 1, 1, 0];
        let singles: Vec<Uuid> = order.iter().map(|&i| [s0, s1][i]).collect();
        let batched: Vec<Uuid> = order.iter().map(|&i| [b0, b1][i]).collect();
        let inputs: Vec<NewAuditEntry> = singles
            .iter()
            .map(|c| new_entry(*c, AuditAction::EventCreated))
            .collect();

        let mut expected = Vec::new();
        for e in &inputs {
            expected.push(svc.log(e.clone()).await.unwrap());
        }
        let batch_inputs: Vec<NewAuditEntry> = inputs
            .iter()
            .zip(&batched)
            .map(|(e, c)| NewAuditEntry {
                community_id: CommunityId::from_uuid(*c),
                ..e.clone()
            })
            .collect();
        let got: Vec<AuditEntry> = svc
            .log_batch(batch_inputs)
            .await
            .into_iter()
            .map(|r| r.unwrap())
            .collect();

        assert_eq!(got.len(), expected.len());
        for (g, x) in got.iter().zip(&expected) {
            // hash and created_at differ (community id and clock are hashed);
            // everything the chain rules decide must match.
            assert_eq!(g.seq, x.seq);
            assert_eq!(g.prev_hash.is_some(), x.prev_hash.is_some());
            assert_eq!(g.action, x.action);
            assert_eq!(g.actor_pubkey, x.actor_pubkey);
            assert_eq!(g.object_id, x.object_id);
            assert_eq!(g.detail, x.detail);
        }

        // Each batched row is stored exactly as returned, links to its
        // predecessor, and the unchanged verifier accepts both pairs.
        for c in [b0, b1] {
            let rows = svc
                .get_entries(CommunityId::from_uuid(c), 1, 100)
                .await
                .unwrap();
            let returned: Vec<&AuditEntry> = got.iter().filter(|e| e.community_id == c).collect();
            assert_eq!(rows.len(), returned.len() + 1);
            for (row, ret) in rows[1..].iter().zip(returned) {
                assert_eq!(row, ret);
            }
            for w in rows.windows(2) {
                assert_eq!(w[1].prev_hash.as_deref(), Some(w[0].hash.as_slice()));
            }
            let last = rows.last().unwrap().seq;
            assert!(svc
                .verify_chain(CommunityId::from_uuid(c), 1, last)
                .await
                .unwrap());
        }
        for c in [s0, s1] {
            let last = svc
                .get_entries(CommunityId::from_uuid(c), 1, 100)
                .await
                .unwrap()
                .len() as i64;
            assert!(svc
                .verify_chain(CommunityId::from_uuid(c), 1, last)
                .await
                .unwrap());
        }
    }

    /// An entry that cannot be written (its community does not exist, so the
    /// foreign key fails) sinks the batch transaction; the others are then
    /// written one at a time, with no gap in seq and a chain that verifies.
    #[tokio::test]
    #[ignore = "requires Postgres"]
    async fn failing_entry_does_not_lose_its_neighbors() {
        let _g = db_lock().lock().await;
        let Some(pool) = test_pool().await else {
            return;
        };
        let svc = AuditService::new(pool.clone());
        let a = make_community(&pool).await;
        let b = make_community(&pool).await;
        let missing = Uuid::new_v4();

        let results = svc
            .log_batch(vec![
                new_entry(a, AuditAction::EventCreated),
                new_entry(missing, AuditAction::EventCreated),
                new_entry(b, AuditAction::EventCreated),
                new_entry(a, AuditAction::ChannelCreated),
            ])
            .await;

        assert_eq!(results.len(), 4);
        assert!(results[1].is_err(), "the orphan entry must fail");
        let seqs: Vec<Option<i64>> = results
            .iter()
            .map(|r| r.as_ref().ok().map(|e| e.seq))
            .collect();
        assert_eq!(seqs, [Some(1), None, Some(1), Some(2)]);
        assert!(svc
            .verify_chain(CommunityId::from_uuid(a), 1, 2)
            .await
            .unwrap());
        assert!(svc
            .verify_chain(CommunityId::from_uuid(b), 1, 1)
            .await
            .unwrap());
    }
}
