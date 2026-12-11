//! Drive actual local grants, tickets, authenticated verification and commit CAS with fixture order.
//! Fixture op@1 has two-byte opaque outputs. Verify its original MAC first; pad only the copy
//! used by the local one-word vector backend and seal that copy under its real grant.
use super::*;
use crate::coordinator::{
    block_time::Monitor,
    dispatch::{self, Plan},
    results::{self, Ledger, Report},
};
use crate::{CpuConfig, VectorOp, VectorSpec, executor::Backend};
use std::collections::{HashMap, HashSet};

#[test]
fn live_grants_and_receipts_follow_every_fixture_cut() {
    for file in [
        "phase1-p0-out-of-order.json",
        "phase1-p1-timeout.json",
        "phase1-p2-t4.json",
    ] {
        let f = fixture(file);
        let config = &f["config"];
        let n = strings(&config["ready_order"]).count() + 1;
        let v = VectorSpec::new(
            field(config, "job_id"),
            VectorOp::Add,
            vec![0.; n],
            vec![0.; n],
            1,
        );
        let desc = dispatch::describe_vector(&v, &CpuConfig::default(), false).unwrap();
        let mut ledger = Ledger::new(Plan::vector(&v, &desc, None)).unwrap();
        ledger.monitor = Some(Monitor::new(&crate::ComputeSpec::Vector(v)));
        let signer = Signer::new(&bytes(field(config, "test_key_hex")));
        let mut grants = HashMap::new();
        let mut held = HashMap::new();
        let mut index = HashSet::new();
        let mut journal = Journal::new(config);
        for event in f["history"]
            .as_array()
            .unwrap()
            .iter()
            .chain(f["inputs"].as_array().unwrap())
        {
            let verdict = journal.apply(&f, event, None);
            let kind = field(event, "kind");
            let b = &event["body"];
            let key = b["attempt"].as_str().unwrap_or("");
            let id = |k: &str| {
                k.trim_start_matches('T')
                    .split('/')
                    .next()
                    .unwrap()
                    .parse::<usize>()
                    .unwrap()
            };
            if index.insert((field(event, "source"), field(event, "event_id"))) {
                match kind {
                    "ClaimBatch" => {
                        for k in strings(&b["members"]) {
                            grants.insert(k, ledger.grant_on(id(k), Backend::Cpu).unwrap());
                        }
                    }
                    "Replace" => {
                        let old = field(b, "old");
                        let next = field(b, "next");
                        let grant = ledger
                            .replace(id(old), grants[old].generation, Backend::Cpu)
                            .unwrap();
                        assert_eq!(format!("T{}/g{}", grant.task, grant.generation), next);
                        grants.insert(next, grant);
                    }
                    "Accepted" => grants[key].ticket.as_ref().unwrap().accept(),
                    "Completed" => grants[key].ticket.as_ref().unwrap().terminal(true),
                    "Released" => grants[key].ticket.as_ref().unwrap().release(),
                    "ResultReport" | "CommitVerified" => {
                        let verified = if kind == "ResultReport" {
                            let raw = &f["reports"][field(b, "report")];
                            check_report(config, key, raw);
                            let data = bytes(field(raw, "bytes_hex"));
                            let mut word = [0u8; 4];
                            word[..data.len()].copy_from_slice(&data);
                            let grant = &grants[key];
                            let report =
                                Report::seal(grant, vec![i32::from_le_bytes(word)], &signer);
                            results::verify(ledger.report_grant(&report).unwrap(), report, &signer)
                                .unwrap()
                        } else {
                            held.remove(key).unwrap()
                        };
                        if event["gate"] == "hold" {
                            held.insert(key, verified);
                        } else {
                            let outcome =
                                ledger.commit(verified, field(event, "ref").into()).unwrap();
                            assert_eq!(
                                format!("{outcome:?}"),
                                verdict["results"].as_array().unwrap().last().unwrap()["code"],
                                "{file} {}",
                                event["ref"]
                            );
                        }
                    }
                    _ => {}
                }
            }
            assert_eq!(
                ledger.committed_count(),
                journal.len("results.committed"),
                "{file} {}",
                event["ref"]
            );
            let receipts = ledger.monitor.as_ref().unwrap().attempts.snapshot();
            assert_eq!(
                receipts
                    .iter()
                    .filter(|r| r.generation == 1 && r.accepted.is_some())
                    .count(),
                journal.len("B.ack")
            );
            assert_eq!(
                receipts
                    .iter()
                    .filter(|r| r.generation == 1 && r.completed.is_some())
                    .count(),
                journal.len("complete.cover")
            );
            assert_eq!(
                receipts.iter().filter(|r| r.committed.is_some()).count(),
                ledger.committed_count()
            );
            for receipt in receipts {
                let name = format!("T{}/g{}", receipt.task, receipt.generation);
                assert_eq!(
                    receipt.released.is_none(),
                    journal.has("dispatch.held", &format!("R/{name}"))
                );
                assert_eq!(
                    receipt.revoked.is_some(),
                    journal.has("results.revoked", &name)
                );
            }
        }
    }
}
