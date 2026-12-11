use super::*;

struct Failure {
    observation: V,
    first: V,
    cursor: V,
}
fn run_fault(fault: &V, inject: bool) -> Failure {
    let base = fixture(field(&fault["base"], "file"));
    let mut clean = Journal::restore(&base);
    let mut live = Journal::restore(&base);
    let target = fault["injection"]["input_index"].as_u64().unwrap() as usize;
    let mut previous = base["snapshot"]["cut_ref"].clone();
    let mut first = V::Null;
    let mut observation = V::Null;
    for (i, e) in base["inputs"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .take(target + 1)
    {
        let before = live.counts();
        let expected = clean.apply(&base, e, None);
        let actual = live.apply(&base, e, inject.then_some(&fault["injection"]));
        for (k, v) in base["assertions"][i].as_object().unwrap() {
            assert_eq!(&expected[k], v);
        }
        let module = [
            ("ingress", "coordinator"),
            ("dispatch", "dispatch"),
            ("expectations", "expectations"),
            ("results", "results"),
        ]
        .into_iter()
        .find(|(k, _)| actual[k] != expected[k]);
        if let Some((_, module)) = module {
            assert_eq!(i, target);
            assert_eq!(actual["hits"], 1);
            let r = &fault["report"];
            first = json!({"phase":"step_assertion","input_index":i,"input_ref":e["ref"],"last_passed_ref":previous,"module":module});
            assert_eq!(first, fault["first_failure"]);
            assert_eq!(
                r["counts"],
                json!({"before":before,"expected_after":expected["counts"],"actual_after":actual["counts"]})
            );
            for v in r["values"].as_array().unwrap() {
                let path = field(v, "path");
                assert_eq!(expected.pointer(path), Some(&v["expected"]));
                assert_eq!(actual.pointer(path), Some(&v["actual"]));
                if let Some(ptr) = v["basis"].as_str() {
                    assert_eq!(base.pointer(ptr), Some(&v["expected"]));
                }
            }
            let missing = diff(&clean.sets, &live.sets);
            let extra = diff(&live.sets, &clean.sets);
            let mut deltas = json!({});
            for k in missing
                .as_object()
                .unwrap()
                .keys()
                .chain(extra.as_object().unwrap().keys())
            {
                let values = |a: &V| a.get(k).cloned().unwrap_or(json!([]));
                deltas[k] = json!({"missing":values(&missing),"extra":values(&extra)});
            }
            assert_eq!(deltas, r["set_diffs"]);
            for evidence in r["evidence"].as_array().unwrap() {
                let raw = base.pointer(field(evidence, "pointer")).unwrap();
                assert_eq!(evidence["ref"], raw["ref"]);
                for (path, value) in evidence["fields"].as_object().unwrap() {
                    assert_eq!(raw.pointer(path), Some(value));
                }
            }
            observation = actual;
            break;
        }
        assert_eq!(actual, expected);
        previous = e["ref"].clone();
    }
    let cursor = json!({"passed":if first.is_null(){target+1}else{target},"consumed":target+1,"last_passed_ref":previous,"next_unconsumed_ref":base["inputs"][target+1]["ref"]});
    Failure {
        observation,
        first,
        cursor,
    }
}
fn verify_effect(effect: &V, actual: &V) {
    assert_eq!(effect["input_ref"], actual["input_ref"]);
    assert_eq!(effect["add"], actual["add"]);
    assert_eq!(effect["remove"], actual["remove"]);
    for (path, value) in effect["fields"].as_object().unwrap() {
        assert_eq!(actual.pointer(path), Some(value));
    }
    if effect["kind"] == "commit" {
        let mut d = effect["decision"].clone();
        let module = d.as_object_mut().unwrap().remove("module").unwrap();
        assert!(
            actual[module.as_str().unwrap()]
                .as_array()
                .unwrap()
                .contains(&d)
        );
    } else {
        assert_eq!(effect["kind"], "observation");
        assert_eq!(actual["ingress"]["original_ref"], effect["input_ref"]);
    }
}
struct Trace {
    first: V,
    finish: V,
    business: Failure,
}
fn oneshot(case: &V) -> Trace {
    let fault = fixture(field(case, "fault_file"));
    let spec = &fault["injection"];
    let business = run_fault(
        &fault,
        case["steps"]
            .as_array()
            .unwrap()
            .iter()
            .any(|s| s["op"] == "visit"),
    );
    let mut claimed = 0;
    let mut confirmed = 0;
    let mut phase = "armed";
    let mut error: Option<&str> = None;
    let mut first = V::Null;
    let mut finish = V::Null;
    let mut receipt = V::Null;
    for (i, s) in case["steps"].as_array().unwrap().iter().enumerate() {
        let state = |phase: &str, claimed: i32, confirmed: i32, error: Option<&str>| json!({"phase":phase,"claimed":claimed,"confirmed":confirmed,"error":error});
        assert_eq!(s["before"], state(phase, claimed, confirmed, error));
        let input = &s["input"];
        let mut out = V::Null;
        match field(s, "op") {
            "visit" => {
                for k in ["input_ref", "input_index", "site", "match_key"] {
                    assert_eq!(input[k], spec[k]);
                }
                assert_eq!(input["session_ref"], case["session_ref"]);
                if claimed > 0 {
                    error = Some("duplicate_hit");
                } else {
                    assert_eq!(input["value"], spec["from"]);
                    claimed = 1;
                    phase = "claimed";
                    out = json!({"kind":"replace","value":spec["to"],"bind_token":"hit"});
                }
            }
            "confirm" => {
                assert_eq!((phase, claimed, confirmed), ("claimed", 1, 0));
                assert_eq!(input, &json!({"token_ref":"hit","effect_ref":"effect"}));
                verify_effect(&case["effect"], &business.observation);
                confirmed = 1;
                phase = "confirmed";
                out = json!({"kind":"ok_unit"});
            }
            "finish" => {
                assert_eq!(input["barrier"], "target_step_drained");
                phase = "finished";
                if claimed == 0 {
                    error = Some("zero_hit");
                } else if confirmed == 0 {
                    error = Some("unconfirmed");
                }
                if error.is_none() {
                    receipt = json!("receipt");
                    out = json!({"kind":"hit_receipt","bind_receipt":receipt,"session_ref":case["session_ref"],"effect_ref":"effect"});
                    for k in [
                        "input_ref",
                        "input_index",
                        "site",
                        "match_key",
                        "from",
                        "to",
                    ] {
                        out[k] = spec[k].clone();
                    }
                }
                finish = json!({"step_index":i,"reason":error,"claimed":claimed,"confirmed":confirmed,"hit_receipts":usize::from(!receipt.is_null())});
            }
            other => panic!("unexpected {other}"),
        }
        if let Some(reason) = error {
            out = json!({"kind":"injection_error","reason":reason});
            if first.is_null() {
                first = json!({"step_index":i,"op":s["op"],"reason":reason});
            }
        }
        assert_eq!(out, s["expect_return"]);
        assert_eq!(s["after"], state(phase, claimed, confirmed, error));
    }
    let outer = &case["outer"];
    assert_eq!(outer["receipt_ref"], receipt);
    for k in ["passed", "consumed", "next_unconsumed_ref"] {
        assert_eq!(outer[k], business.cursor[k]);
    }
    assert_eq!(
        outer["first_failure_pointer"].is_null(),
        business.first.is_null()
    );
    Trace {
        first,
        finish,
        business,
    }
}
#[test]
fn all_injection_sites_and_oneshot_settlements() {
    for id in [
        "a3",
        "a4",
        "b1",
        "c5",
        "c5-duplicate-hit",
        "c5-unconfirmed",
        "c5-zero-hit",
    ] {
        oneshot(&fixture(&format!("phase1-oneshot-{id}.json")));
    }
}

fn report(case: &V) -> [V; 2] {
    let source = fixture(field(case, "oneshot_file"));
    let t = oneshot(&source);
    let fault = fixture(field(&source, "fault_file"));
    let base = fixture(field(&fault["base"], "file"));
    let oracle = [t.first.clone(), t.business.first.clone()];
    let mut delivered = oracle.clone();
    let mut seen = BTreeSet::new();
    for inj in case["injections"].as_array().unwrap() {
        let site = field(inj, "site");
        let side = match site {
            "protocol.first_error_delivery" => 0,
            "business.first_failure_delivery" => 1,
            _ => panic!("invalid site {site}"),
        };
        assert!(seen.insert(side));
        assert_eq!(inj["required_hits"], 1);
        assert_eq!(delivered[side], inj["from"]);
        delivered[side] = inj["to"].clone();
    }
    for (i, side) in ["protocol", "business"].into_iter().enumerate() {
        let v = &case["expected_verdict"][side];
        let mismatch = delivered[i] != oracle[i];
        assert_eq!(v["status"], if mismatch { "mismatch" } else { "match" });
        assert_eq!(v["expected"], oracle[i]);
        assert_eq!(v["received"], delivered[i]);
        let first = if !mismatch {
            V::Null
        } else if i == 0 {
            json!({"step_index":t.first["step_index"],"op":t.first["op"],"basis":format!("oneshot#/steps/{}/expect_return",t.first["step_index"])})
        } else {
            let b = &t.business.first;
            json!({"input_index":b["input_index"],"input_ref":b["input_ref"],"module":b["module"],"basis":"fault#/first_failure"})
        };
        assert_eq!(v["first_difference"], first);
        if i == 0 {
            assert_eq!(v["finish"], t.finish);
        } else {
            assert_eq!(v["cursor"], t.business.cursor);
        }
        for ev in v["evidence_refs"].as_array().unwrap() {
            let (file, path) = field(ev, "basis").split_once('#').unwrap();
            let raw = match file {
                "base" => &base,
                "fault" => &fault,
                "oneshot" => &source,
                _ => panic!("unknown source"),
            }
            .pointer(path)
            .unwrap();
            if ev["raw"] == "journal.envelope" {
                assert_eq!(raw["ref"], ev["key"]);
            }
        }
    }
    assert_eq!(
        case["expected_verdict"]["status"],
        if oracle == delivered {
            "match"
        } else {
            "mismatch"
        }
    );
    delivered
}
#[test]
fn independent_protocol_and_business_verdicts() {
    for suffix in ["both", "protocol-only", "business-only"] {
        report(&fixture(&format!("phase1-replay-fault-c5-{suffix}.json")));
    }
}
#[test]
fn receipt_delivery_uses_bound_sequence_and_independent_first_error() {
    for suffix in [
        "both-crossed-seq",
        "protocol-only-duplicate-receive",
        "business-only-missing-receive",
    ] {
        let f = fixture(&format!("phase1-receipt-audit-c5-{suffix}.json"));
        let c = fixture(field(&f, "report_file"));
        let outputs = report(&c);
        let sides = ["protocol", "business"];
        let side = |v: &V| sides.iter().position(|s| v == s).unwrap();
        let mut issued = vec![];
        let mut accepted = vec![];
        let mut rejected = vec![];
        let mut attempts = vec![];
        let mut counts = [[0; 3]; 2];
        let mut attempt_counts = [0; 2];
        let mut bindings = BTreeMap::new();
        let mut outstanding = BTreeMap::new();
        let mut first = V::Null;
        let mut settled = None;
        for (i, s) in f["steps"].as_array().unwrap().iter().enumerate() {
            let input = &s["input"];
            let result = match field(s, "op") {
                "deliver" => {
                    let k = side(&input["site"]);
                    let seq = field(s, "bind_seq").to_string();
                    assert_eq!(input["value"], c["expected_verdict"][sides[k]]["expected"]);
                    assert!(bindings.insert(seq.clone(), (i, k)).is_none());
                    outstanding.insert(seq, k);
                    let changed = input["value"] != outputs[k];
                    counts[k][0] += 1;
                    counts[k][1] += i32::from(changed);
                    issued.push(i);
                    json!({"mode":if changed{"replace"}else{"pass"},"value":outputs[k]})
                }
                "record_received" => {
                    let k = side(&input["receiver"]);
                    let reported = field(input, "seq_ref");
                    let (seq, (read, owner)) = bindings
                        .iter()
                        .find(|(_, v)| v.0 == input["read_from"].as_u64().unwrap() as usize)
                        .unwrap();
                    assert_eq!(*owner, k);
                    assert_eq!(outputs[k], input["value"]);
                    attempts.push(i);
                    attempt_counts[k] += 1;
                    let (wrong_step, wrong_side) = bindings[reported];
                    let reason = if reported != seq {
                        "crossed_seq"
                    } else if !outstanding.contains_key(seq) {
                        "duplicate_receive"
                    } else {
                        ""
                    };
                    if reason.is_empty() {
                        outstanding.remove(seq);
                        accepted.push(i);
                        counts[k][2] += 1;
                        json!({"outcome":"accepted"})
                    } else {
                        let mut evidence: BTreeSet<_> =
                            [i, *read, wrong_step].into_iter().collect();
                        for &previous in &accepted {
                            let prior = &f["steps"][previous];
                            if prior["input"]["seq_ref"] == reported {
                                evidence.insert(previous);
                            }
                        }
                        if first.is_null() {
                            first = json!({"at":i,"reason":reason,"owner":sides[wrong_side],"receiver":sides[k],"reported_seq":reported,"expected_seq":seq,"evidence_steps":evidence});
                        }
                        rejected.push(i);
                        json!({"outcome":"rejected","reason":reason})
                    }
                }
                "finish" => {
                    settled = Some(i);
                    if first.is_null()
                        && let Some((seq, &k)) = outstanding.first_key_value()
                    {
                        first = json!({"at":i,"reason":"missing_receive","owner":sides[k],"receiver":null,"reported_seq":null,"expected_seq":seq,"evidence_steps":[bindings[seq].0,i]});
                    }
                    json!({"status":"failed","first_error_step":first["at"]})
                }
                op => panic!("unknown receipt operation {op}"),
            };
            let expect = &s["expect"];
            assert_eq!(expect["result"], result);
            assert_eq!(expect["attempt_counts"], json!(attempt_counts));
            assert_eq!(
                expect["counts"],
                json!({"protocol":counts[0],"business":counts[1]})
            );
            assert_eq!(
                expect["pending"],
                json!(outstanding.keys().collect::<Vec<_>>())
            );
        }
        let pending = outstanding
            .iter()
            .map(|(seq, &k)| json!({"seq_ref":seq,"site":sides[k],"issued_at":bindings[seq].0}))
            .collect::<Vec<_>>();
        let audit = json!({"status":if first.is_null(){"ok"}else{"failed"},"issued_steps":issued,"receipt_attempt_steps":attempts,"accepted_steps":accepted,"rejected_steps":rejected,"first_error":first,"pending":pending,"settled_at":settled});
        assert_eq!(audit, f["expected_audit"]);
    }
}
