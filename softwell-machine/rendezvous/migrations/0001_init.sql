-- softwell-machine — rendezvous D1 schema
-- (docs/HOSTLESS-ENDPOINT.md §2.2, build step 2).
--
-- One row per donor, keyed by donor id, with a server-set expiry.
-- The allowlist holds donor public keys, each row signed by the
-- owner (§2.3). Apply with:
--   npx wrangler d1 migrations apply softwell-rendezvous --local
--   npx wrangler d1 migrations apply softwell-rendezvous --remote

CREATE TABLE IF NOT EXISTS donors (
  donor_id    TEXT PRIMARY KEY,
  pubkey      TEXT NOT NULL,
  record_json TEXT NOT NULL,
  expires_at  INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_donors_expires_at ON donors (expires_at);

CREATE TABLE IF NOT EXISTS allowlist (
  pubkey    TEXT PRIMARY KEY,
  signature TEXT NOT NULL,
  added_at  INTEGER NOT NULL
);
