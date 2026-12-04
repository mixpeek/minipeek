# Commit objects written by Mixpeek's MVS shard

These five `.wal` files were written by the MVS shard's own v2 encoder (`v2::write::frame::encode`, Mixpeek
`dc6b927caab`), using `minipeek_check.rs` built as an example of the shard crate (`minipeek_check encode DIR`).
`commit-N.json` is what the shard put into commit N. They cover:

- dense, sparse and multi-vector upserts;
- a patch, a delete, a delete-by-filter and a namespace delete;
- one body over 64 KiB, stored as zstd.

`tests/test_mvs.py` requires minipeek to do two things with them:

- decode every file to the same ops;
- encode the ops of each uncompressed commit to exactly the shard's bytes.

The same tool's `decode` mode runs in the other direction. On 2026-12-03 it read every commit minipeek wrote for
the example namespaces: 22 commits and 65 ops, one of them zstd. Mixpeek's standalone reader (`msf-read`,
`mvs v2-fsck --strict`) checked the same prefixes and reported 0 failures.
