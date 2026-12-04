//! Cross-check minipeek's .mvs bytes against the shard's own v2 frame code.
//!
//!   minipeek_check decode <file.wal>...      decode with v2::write::frame::decode; print JSON per commit
//!   minipeek_check encode <out_dir>          write fixture commits with v2::write::frame::encode
use mvs_shard::v2::types::{Op, VectorData};
use mvs_shard::v2::write::frame;
use serde_json::{json, Value};

fn vec_json(v: &VectorData) -> Value {
    match v {
        VectorData::Dense(d) => json!({"dense": d}),
        VectorData::Sparse { indices, values } => json!({"sparse": {"indices": indices, "values": values}}),
        VectorData::Multi(m) => json!({"multi": m}),
    }
}

fn op_json(op: &Op) -> Value {
    match op {
        Op::Upsert { id, vectors, payload } => json!({"op": "upsert", "id": id,
            "vectors": vectors.iter().map(|(n, v)| json!([n, vec_json(v)])).collect::<Vec<_>>(), "payload": payload}),
        Op::Patch { id, set, unset } => json!({"op": "patch", "id": id, "set": set, "unset": unset}),
        Op::Delete { id } => json!({"op": "delete", "id": id}),
        Op::DeleteByFilter { filter } => json!({"op": "delete_by_filter", "filter": filter.0}),
        Op::DeleteNamespace => json!({"op": "delete_namespace"}),
    }
}

fn fixtures() -> Vec<(u64, Vec<Op>)> {
    let mut big = Vec::new();
    for i in 0..300 {
        big.push(Op::Upsert {
            id: format!("doc_{i:04}"),
            vectors: vec![("emb".into(), VectorData::Dense((0..128).map(|j| ((i * 128 + j) as f32) * 0.001).collect()))],
            payload: json!({"document_id": format!("doc_{i:04}"), "n": i}),
        });
    }
    vec![
        (1, vec![
            Op::Upsert {
                id: "doc_a".into(),
                vectors: vec![
                    ("text".into(), VectorData::Dense(vec![0.5, -1.25, 3.0, 0.0])),
                    ("splade".into(), VectorData::Sparse { indices: vec![2, 7, 11], values: vec![0.25, 0.5, 1.0] }),
                    ("colbert".into(), VectorData::Multi(vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]])),
                ],
                payload: json!({"collection_id": "col_1", "document_id": "doc_a", "title": "héllo", "n": 3,
                                "tags": ["x", "y"], "_internal": {"lineage": {"root_object_id": "obj_1"}}}),
            },
            Op::Upsert { id: "doc_b".into(), vectors: vec![], payload: json!({"document_id": "doc_b", "ok": true, "none": null}) },
        ]),
        (2, vec![
            Op::Patch { id: "doc_a".into(), set: json!({"title": "bye"}).as_object().unwrap().clone(), unset: vec!["tags".into()] },
            Op::Delete { id: "doc_b".into() },
        ]),
        (3, vec![Op::DeleteByFilter { filter: mvs_shard::v2::types::FilterJson(json!({"field": "n", "match": {"value": 3}})) }]),
        (4, big),
        (5, vec![Op::DeleteNamespace]),
    ]
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("decode") => {
            for p in &args[2..] {
                let bytes = std::fs::read(p)?;
                let c = frame::decode(&bytes).map_err(|e| anyhow::anyhow!("{p}: {e:?}"))?;
                let ops: Vec<Value> = c.ops.iter().map(op_json).collect();
                println!("{}", json!({"file": p, "commit": c.commit_no, "nonce": c.nonce, "created_ms": c.created_ms,
                                      "writer": hex(&c.writer), "ops": ops}));
            }
        }
        Some("encode") => {
            let out = std::path::Path::new(&args[2]);
            std::fs::create_dir_all(out)?;
            for (n, ops) in fixtures() {
                let bytes = frame::encode(n, [7u8; 16], 0x0123_4567_89ab_cdef + n, 1_764_000_000_000 + n, &ops)
                    .map_err(|e| anyhow::anyhow!("{e:?}"))?;
                std::fs::write(out.join(format!("{:020}.wal", u64::MAX - n)), &bytes)?;
                let ops: Vec<Value> = ops.iter().map(op_json).collect();
                std::fs::write(out.join(format!("commit-{n}.json")), serde_json::to_vec_pretty(&json!({"commit": n, "ops": ops}))?)?;
            }
        }
        _ => anyhow::bail!("usage: minipeek_check decode FILE... | encode DIR"),
    }
    Ok(())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
