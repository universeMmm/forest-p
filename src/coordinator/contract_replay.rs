//! Deterministic event driver for the phase-1 protocol fixtures. The oracle is
//! read after each event has already been applied. All references are ingress IDs.
use crate::auth::{Identity, Signer};
use hmac::Mac;
use serde_json::{Value as V, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

type Sets = BTreeMap<String, BTreeSet<String>>;
fn field<'a>(v: &'a V, k: &str) -> &'a str {
    v[k].as_str().unwrap()
}
fn strings(v: &V) -> impl Iterator<Item = &str> {
    v.as_array().unwrap().iter().map(|v| v.as_str().unwrap())
}
fn fixture(name: &str) -> V {
    // Cargo runs unit tests from the package root. Resolve fixtures there
    // even when the test executable was cached in a different checkout.
    let root = std::path::Path::new("docs/fixtures");
    assert!(
        std::path::Path::new(name)
            .file_name()
            .is_some_and(|f| f == name)
    );
    let path = root.join(name);
    let data = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("Cannot read {}: {error}", path.display()));
    serde_json::from_slice(&data).unwrap()
}
fn bytes(s: &str) -> Vec<u8> {
    assert!(s.len().is_multiple_of(2));
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
fn check_report(config: &V, attempt: &str, r: &V) {
    let (task, g) = attempt.split_once("/g").unwrap();
    let digest: [u8; 32] = Sha256::digest(bytes(field(r, "bytes_hex"))).into();
    assert_eq!(r["attempt"], attempt);
    assert_eq!(r["executor"], config["cpu"]);
    assert_eq!(
        r["object"],
        format!("{}/{attempt}/out0/v1", field(config, "job_id"))
    );
    assert_eq!(bytes(field(r, "output_sha256")), digest);
    let input: [u8; 32] = Sha256::digest(task.as_bytes()).into();
    assert_eq!(
        strings(&r["input_sha256"]).map(bytes).collect::<Vec<_>>(),
        [input.to_vec()]
    );
    Signer::new(&bytes(field(config, "test_key_hex")))
        .message(
            Identity {
                job: field(config, "job_id"),
                task,
                generation: g.parse().unwrap(),
                executor: field(r, "executor"),
                operator: field(config, "operator"),
            },
            &[input],
            &digest,
        )
        .verify_slice(&bytes(field(r, "tag_hex")))
        .unwrap();
}
#[derive(Default)]
struct Journal {
    sets: Sets,
    refs: BTreeMap<(String, String), String>,
    receipts: BTreeMap<String, String>,
    seen: BTreeMap<(String, String), String>,
    close: Option<String>,
}
fn diff(a: &Sets, b: &Sets) -> V {
    let mut out = serde_json::Map::new();
    for (key, v) in a {
        let other = b.get(key).cloned().unwrap_or_default();
        let delta: Vec<_> = v.difference(&other).collect();
        if !delta.is_empty() {
            out.insert(key.clone(), json!(delta));
        }
    }
    out.into()
}
impl Journal {
    fn new(config: &V) -> Self {
        let mut state = Self::default();
        for task in strings(&config["ready_order"]) {
            state.add("dispatch.ready", task);
        }
        state
    }
    fn add(&mut self, k: &str, v: &str) {
        self.sets.entry(k.into()).or_default().insert(v.into());
    }
    fn pop(&mut self, k: &str, v: &str) -> bool {
        self.sets.entry(k.into()).or_default().remove(v)
    }
    fn has(&self, k: &str, v: &str) -> bool {
        self.sets.get(k).is_some_and(|set| set.contains(v))
    }
    fn len(&self, k: &str) -> usize {
        self.sets.get(k).map_or(0, BTreeSet::len)
    }
    fn remember(&mut self, k: &str, id: &str, r: &str) -> String {
        self.refs
            .entry((k.into(), id.into()))
            .or_insert_with(|| r.into())
            .clone()
    }
    fn source(&self, k: &str, id: &str) -> String {
        self.refs[&(k.into(), id.into())].clone()
    }
    fn counts(&self) -> V {
        let n = |s| self.len(s);
        json!({"dispatch":[n("B.sent"),n("B.ack"),n("B.pending"),n("B.unknown"),n("dispatch.held"),n("J.edges"),n("J.ready")],
        "expectations":[n("accept.cover"),n("complete.cover"),n("trial.active"),n("trial.timeout")],"results":[n("results.holders"),n("results.committed")]})
    }
    fn handoff(&mut self, batch: &str, a: &str, e: &str, out: &mut Vec<V>, duplicates: bool) {
        assert!(self.has(&format!("{batch}.members"), a));
        if self.pop(&format!("{batch}.unknown"), a) {
            self.add(&format!("{batch}.sent"), a);
            self.remember("handoff", a, e);
            if batch == "B" {
                self.add("B.pending", a);
            }
            out.push(
                json!({"code":"HandoffConfirmed","key":a,"refs":[self.source("batch_sent",batch)]}),
            );
        } else if duplicates {
            out.push(json!({"code":"DuplicateHandoff","key":a,"refs":[self.source("handoff",a)]}));
        }
    }
    fn apply(&mut self, f: &V, e: &V, injection: Option<&V>) -> V {
        let c = &f["config"];
        let b = &e["body"];
        let id = field(e, "ref");
        let mut hits = 0;
        let mut visit = |site: &str, key: &str, original: &str| -> String {
            if let Some(v) = injection
                && v["input_ref"] == id
                && v["site"] == site
                && v["match_key"] == key
            {
                assert_eq!(v["from"], original);
                hits += 1;
                return field(v, "to").into();
            }
            original.into()
        };
        let before = self.sets.clone();
        let old_receipts = self.receipts.clone();
        let mut d = vec![];
        let mut x = vec![];
        let mut r = vec![];
        let mut ingress = V::Null;
        let batch = b["batch"].as_str().unwrap_or_default();
        let a = b["attempt"].as_str().unwrap_or_default();
        let t = a.split('/').next().unwrap();
        let kind = field(e, "kind");
        let event = (
            field(e, "source").to_owned(),
            field(e, "event_id").to_owned(),
        );
        if let Some(orig) = self.seen.get(&event) {
            ingress = json!(visit("driver.ingress_original_ref", a, orig));
        } else {
            self.seen.insert(event, id.into());
            let record = |code: &str, key: &str, refs: Vec<String>| json!({"code":code,"key":key,"refs":refs});
            match kind {
                "ClaimBatch" => {
                    for a in strings(&b["members"]) {
                        let task = a.split('/').next().unwrap();
                        assert!(self.pop("dispatch.ready", task));
                        self.add("B.members", a);
                        self.add("results.holders", a);
                        self.add("dispatch.held", &format!("R/{a}"));
                        self.remember("grant", a, id);
                    }
                    self.remember("batch", batch, id);
                    self.add("trial.active", field(b, "trial"));
                    for w in strings(&c["window_ids"]) {
                        self.add("windows.open", w);
                    }
                }
                "Sent" => {
                    self.remember("batch_sent", batch, id);
                    for a in self.sets[&format!("{batch}.members")].clone() {
                        self.add(&format!("{batch}.unknown"), &a);
                    }
                    d.push(record("Sent", batch, vec![self.source("batch", batch)]));
                }
                "HandoffReport" => {
                    for a in strings(&b["handed"]) {
                        self.handoff(batch, a, id, &mut d, true);
                    }
                    for v in &mut d {
                        if v["code"] == "DuplicateHandoff" {
                            v["refs"][0] = json!(visit(
                                "dispatch.duplicate_handoff_ref",
                                field(v, "key"),
                                v["refs"][0].as_str().unwrap()
                            ));
                        }
                    }
                }
                "Accepted" | "Completed" => {
                    assert_eq!(b["reservation"], format!("R/{a}"));
                    assert!(self.has(&format!("{batch}.members"), a));
                    let ack = kind == "Accepted";
                    if ack {
                        self.handoff(batch, a, id, &mut d, false);
                        self.pop("B.pending", a);
                        self.add(&format!("{batch}.ack"), a);
                        self.remember("ack", a, id);
                        d.push(record("Accepted", a, vec![self.source("handoff", a)]));
                    }
                    if batch == field(c, "batch") {
                        let (set, w) = if ack {
                            ("accept.cover", "cpu-accept/v1")
                        } else {
                            ("complete.cover", "cpu-complete/v1")
                        };
                        let mut refs = vec![];
                        if ack || self.has("results.revoked", a) {
                            refs.push(self.source("grant", a));
                        }
                        if !ack {
                            refs.push(self.source("ack", a));
                        }
                        self.add(set, a);
                        x.push(record("Covered", &format!("{w}:{a}"), refs));
                        if self.len(set) == self.len("B.members") {
                            self.pop("windows.open", w);
                            self.add("windows.closed", w);
                            x.push(record("Closed", w, vec![id.into()]));
                        }
                    } else {
                        if !ack {
                            self.add("retry.completed", a);
                        }
                        x.push(record(
                            if ack {
                                "RetryAccepted"
                            } else {
                                "RetryCompleted"
                            },
                            a,
                            vec![self.source("ack", a)],
                        ));
                    }
                }
                "Replace" => {
                    let old = field(b, "old");
                    let new = field(b, "next");
                    assert!(self.pop("results.holders", old));
                    let (ot, og) = old.split_once("/g").unwrap();
                    let (nt, ng) = new.split_once("/g").unwrap();
                    assert_eq!(ot, nt);
                    assert_eq!(og.parse::<u64>().unwrap() + 1, ng.parse::<u64>().unwrap());
                    self.add("results.revoked", old);
                    self.remember("revoked", old, id);
                    self.add("results.holders", new);
                    self.remember("grant", new, id);
                    self.remember("batch", batch, id);
                    self.add(&format!("{batch}.members"), new);
                    self.add("dispatch.held", field(b, "reservation"));
                    d.push(record("Reserved", field(b, "reservation"), vec![id.into()]));
                    r.push(record("Revoked", old, vec![self.source("grant", old)]));
                    r.push(record("Granted", new, vec![id.into()]));
                }
                "ResultReport" | "CommitVerified" => {
                    if kind == "ResultReport" {
                        check_report(c, a, &f["reports"][field(b, "report")]);
                        let original = self.remember("verified", a, id);
                        r.push(record("Verified", a, vec![original]));
                    }
                    let proof = self.source("verified", a);
                    if e["gate"] == "hold" {
                        self.add("results.verified_waiting", a);
                    } else {
                        if kind == "CommitVerified" {
                            assert!(self.pop("results.verified_waiting", a));
                            assert_eq!(b["verified_ref"], proof);
                        }
                        if self.has("results.revoked", a) {
                            let rev = self.source("revoked", a);
                            let refs = if let Some(commit) = self.receipts.get(t) {
                                vec![rev, commit.clone()]
                            } else {
                                vec![proof, rev]
                            };
                            r.push(record("StaleAttempt", a, refs));
                        } else if let Some(orig) = self.receipts.get(t) {
                            r.push(record("AlreadyCommitted", a, vec![orig.clone()]));
                        } else {
                            assert!(self.pop("results.holders", a));
                            self.receipts.insert(t.into(), id.into());
                            self.add("results.committed", a);
                            self.add("J.edges", t);
                            d.push(record("EdgeSatisfied", t, vec![id.into()]));
                            if self.len("J.edges") == strings(&c["join_slots"]).count() {
                                self.add("J.ready", field(c, "join"));
                                d.push(record("JoinReady", field(c, "join"), vec![id.into()]));
                            }
                            r.push(record("Committed", a, vec![self.source("grant", a), proof]));
                        }
                    }
                }
                "TrialDeadline" => {
                    let trial = field(b, "trial");
                    let clock = e["deliver_ms"].as_u64().unwrap();
                    let due = ["send_ms", "u_ms", "g_ms"]
                        .iter()
                        .map(|k| c[*k].as_u64().unwrap())
                        .sum::<u64>();
                    assert_eq!(b["deadline_ms"], due);
                    if let Some(close) = &self.close {
                        x.push(record("AlreadyClosed", trial, vec![close.clone()]));
                    } else {
                        let code = visit(
                            "expectations.trial_verdict",
                            trial,
                            if clock >= due {
                                "TimeoutUnlocked"
                            } else {
                                "RecheckPending"
                            },
                        );
                        let mut refs = vec![self.source("batch_sent", field(c, "batch"))];
                        if code == "TimeoutUnlocked" {
                            assert!(self.pop("trial.active", trial));
                            self.add("trial.timeout", trial);
                            self.close = Some(id.into());
                            refs.push(id.into());
                        }
                        x.push(record(&code, trial, refs));
                    }
                }
                "Released" => {
                    assert_eq!(b["amount"], 1);
                    assert_eq!(field(b, "reservation"), format!("R/{a}"));
                    let part = field(b, "part");
                    let raw = field(b, "reservation");
                    let sel = visit(
                        "dispatch.release_reservation",
                        &format!("{raw}#{part}"),
                        raw,
                    );
                    let key = format!("{sel}#{part}");
                    if self.pop("dispatch.held", &sel) {
                        self.add("dispatch.released", &key);
                        self.remember("release", &key, id);
                        d.push(record(
                            "Released",
                            &key,
                            vec![self.source("grant", sel.strip_prefix("R/").unwrap())],
                        ));
                    } else {
                        d.push(record(
                            "DuplicateRelease",
                            &key,
                            vec![self.source("release", &key)],
                        ));
                    }
                }
                _ => panic!("unknown input {kind}"),
            }
        }
        let added: BTreeMap<_, _> = self
            .receipts
            .iter()
            .filter(|(k, _)| !old_receipts.contains_key(*k))
            .collect();
        json!({"input_ref":id,"dispatch":d,"expectations":x,"results":r,"counts":self.counts(),"add":diff(&self.sets,&before),"remove":diff(&before,&self.sets),"receipt_set":added,
         "ingress":{"original_ref":ingress},"trial_close_ref":self.close,"hits":hits})
    }
    fn restore(f: &V) -> Self {
        let mut j = Self::new(&f["config"]);
        let history = f["history"].as_array().unwrap();
        for e in history {
            j.apply(f, e, None);
        }
        let s = &f["snapshot"];
        assert_eq!(s["cut_ref"], history.last().unwrap()["ref"]);
        assert_eq!(s["through_seq"], history.len());
        assert_eq!(s["clock_ms"], history.last().unwrap()["deliver_ms"]);
        assert_eq!(s["counts"], j.counts());
        assert_eq!(s["receipts"], json!(j.receipts));
        assert_eq!(s["trial_close_ref"], json!(j.close));
        let expected: Sets = serde_json::from_value(s["sets"].clone()).unwrap();
        assert_eq!(diff(&expected, &j.sets), json!({}));
        assert_eq!(diff(&j.sets, &expected), json!({}));
        j
    }
}
#[test]
fn replay_all_business_steps_and_snapshot_cuts() {
    for file in [
        "phase1-p0-out-of-order.json",
        "phase1-p1-timeout.json",
        "phase1-p2-t4.json",
    ] {
        let f = fixture(file);
        let mut j = Journal::restore(&f);
        let inputs = f["inputs"].as_array().unwrap();
        assert_eq!(inputs.len(), f["assertions"].as_array().unwrap().len());
        for (i, e) in inputs.iter().enumerate() {
            let actual = j.apply(&f, e, None);
            let expected = &f["assertions"][i];
            for (k, v) in expected.as_object().unwrap() {
                assert_eq!(&actual[k], v, "{file} {} {k}", e["ref"]);
            }
            let next = match field(e, "ref") {
                "A8.3" if file.contains("p0") => Some("phase1-p1-timeout.json"),
                "B4" if file.contains("p1") => Some("phase1-p2-t4.json"),
                _ => None,
            };
            if let Some(n) = next {
                let next = fixture(n);
                let restored = Journal::restore(&next);
                assert_eq!(restored.sets, j.sets);
                assert_eq!(restored.refs, j.refs);
                assert_eq!(restored.receipts, j.receipts);
                assert_eq!(restored.close, j.close);
            }
        }
    }
}

mod faults;

mod authority;
