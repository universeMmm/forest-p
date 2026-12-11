//! Both counterfactuals are projected through the same DAG progress snapshot.
use super::*;
use crate::FinishEstimate;
use std::time::Duration;
pub(super) struct Topology {
    pub order: Vec<usize>,
    pub parents: Vec<Vec<usize>>,
    pub classes: Vec<String>,
}
#[derive(Default)]
struct Progress {
    start: Option<Duration>,
    finish: Option<Duration>,
    cost: Option<Duration>,
}
struct State {
    nodes: Vec<Progress>,
    durations: HashMap<String, VecDeque<Duration>>,
}
pub(in crate::coordinator) struct GraphClock {
    start: Instant,
    topology: Topology,
    state: Mutex<State>,
}
#[derive(Clone)]
pub(in crate::coordinator) struct NodeClock {
    pub graph: Arc<GraphClock>,
    pub node: usize,
}
impl GraphClock {
    pub(super) fn new(topology: Topology, start: Instant) -> Self {
        let nodes = (0..topology.parents.len())
            .map(|_| Progress::default())
            .collect();
        Self {
            start,
            topology,
            state: Mutex::new(State {
                nodes,
                durations: Default::default(),
            }),
        }
    }
    pub(super) fn started(&self, i: usize, start: Duration, estimate: Option<Duration>) {
        let mut s = self.state.lock().unwrap();
        s.nodes[i].start = Some(start);
        s.nodes[i].cost = estimate;
    }
    pub(super) fn finished(&self, i: usize, at: Duration) {
        let mut s = self.state.lock().unwrap();
        let node = &mut s.nodes[i];
        node.finish = Some(at);
        if let Some(start) = node.start {
            let samples = s
                .durations
                .entry(self.topology.classes[i].clone())
                .or_default();
            if samples.len() == 32 {
                samples.pop_front();
            }
            samples.push_back(at.saturating_sub(start));
        }
    }
    fn end(
        &self,
        s: &State,
        node: usize,
        finish: Option<Duration>,
        now: Duration,
    ) -> Option<Duration> {
        let mut ends = vec![Duration::ZERO; s.nodes.len()];
        for &i in &self.topology.order {
            let p = &s.nodes[i];
            ends[i] = if i == node {
                finish?
            } else if let Some(at) = p.finish {
                at
            } else {
                let deps = self.topology.parents[i]
                    .iter()
                    .map(|j| ends[*j])
                    .max()
                    .unwrap_or_default();
                let cost = p.cost.or_else(|| {
                    let samples = s.durations.get(&self.topology.classes[i])?;
                    if samples.len() < 3 {
                        return None;
                    }
                    let mut v = samples.iter().copied().collect::<Vec<_>>();
                    v.sort_unstable();
                    Some(v[v.len() / 2])
                })?;
                let begin = p.start.unwrap_or_else(|| deps.max(now));
                begin.checked_add(cost)?.max(now)
            };
        }
        ends.into_iter().max()
    }
}
impl NodeClock {
    pub(in crate::coordinator) fn compare(
        &self,
        origin: Instant,
        local: FinishEstimate,
    ) -> FinishEstimate {
        let graph = &self.graph;
        let snapshot = graph.state.lock().unwrap();
        let offset = origin.saturating_duration_since(graph.start);
        let now = graph.start.elapsed();
        let estimate = |v: Option<Duration>| {
            graph.end(
                &snapshot,
                self.node,
                v.and_then(|t| offset.checked_add(t)),
                now,
            )
        };
        let original = estimate(local.original);
        let alternative = estimate(local.alternative);
        FinishEstimate::from_plans(original, alternative, false)
    }
}
#[test]
fn last_output_depends_on_the_critical_branch_only() {
    let top = Topology {
        order: vec![0, 1, 2],
        parents: vec![vec![], vec![], vec![0, 1]],
        classes: vec!["left".into(), "right".into(), "join".into()],
    };
    let clock = GraphClock::new(top, Instant::now());
    let ms = Duration::from_millis;
    clock.started(1, Duration::ZERO, Some(ms(80)));
    let mut s = clock.state.lock().unwrap();
    s.nodes[2].cost = Some(ms(5));
    assert_eq!(clock.end(&s, 0, Some(ms(100)), ms(1)), Some(ms(105)));
    assert_eq!(clock.end(&s, 0, Some(ms(90)), ms(1)), Some(ms(95)));
    assert_eq!(clock.end(&s, 0, Some(ms(70)), ms(1)), Some(ms(85)));
    assert_eq!(clock.end(&s, 0, Some(ms(50)), ms(1)), Some(ms(85)));
}
