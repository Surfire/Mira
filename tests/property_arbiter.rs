use mira::arbiter::{ArbiterCore, ResidencyState};

#[test]
fn property_zero_inflight_eviction_and_strict_max_hot_budget() {
    let catalog: Vec<String> = (0..6).map(|i| format!("model-{i}")).collect();

    for max_hot in [1usize, 2, 3] {
        let mut core = ArbiterCore::new(max_hot, []);
        core.sync_catalog(&catalog);

        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (max_hot as u64);
        let mut next = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..800 {
            let target = &catalog[(next() as usize) % catalog.len()];
            match next() % 6 {
                0..=2 => {
                    if !core.try_fast_acquire(target) {
                        let victims = core.plan_evictions(target);
                        for v in &victims {
                            assert_ne!(v, target, "step {step}: evicted target");
                            assert_eq!(
                                core.inflight_count(v),
                                0,
                                "step {step}: evicted inflight {v}"
                            );
                            assert!(!core.is_pinned(v), "step {step}: evicted pinned {v}");
                            core.mark_evicted(v);
                        }
                        core.commit_acquire(target);
                        if core.hot_count() > max_hot {
                            let evictable: Vec<&String> = catalog
                                .iter()
                                .filter(|m| {
                                    *m != target
                                        && core.states[*m] == ResidencyState::Loaded
                                        && core.inflight_count(m) == 0
                                        && !core.is_pinned(m)
                                })
                                .collect();
                            assert!(
                                evictable.is_empty(),
                                "step {step} max_hot={max_hot}: hot={} with evictable {:?}",
                                core.hot_count(),
                                evictable
                            );
                        }
                    }
                }
                3 => {
                    if core.inflight_count(target) > 0 {
                        core.release_inflight(target);
                    }
                }
                4 => {
                    if core.is_pinned(target) {
                        core.set_pinned(target, false);
                    } else if core.pinned.len() + 1 < max_hot {
                        core.set_pinned(target, true);
                    }
                }
                _ => {
                    // Simulate manual release attempt: must only be allowed when idle
                    if core.can_manual_release(target) {
                        core.mark_evicted(target);
                    } else {
                        assert!(core.inflight_count(target) > 0);
                    }
                }
            }

            // Invariant 1: Every in-flight model is Loaded
            for m in &catalog {
                if core.inflight_count(m) > 0 {
                    assert_eq!(core.states[m], ResidencyState::Loaded);
                }
            }
        }
    }
}

#[test]
fn catalog_removal_clears_state_and_pin() {
    let mut core = ArbiterCore::new(2, ["m1".to_string()]);
    core.sync_catalog(&["m1".into(), "m2".into()]);
    core.commit_acquire("m1");
    core.release_inflight("m1");

    let removed = core.sync_catalog(&["m2".into()]);
    assert_eq!(removed, vec!["m1".to_string()]);
    assert!(!core.is_pinned("m1"));
    assert!(!core.states.contains_key("m1"));
}

#[test]
fn property_lockless_probes_never_corrupt_releasing_or_inflight_states() {
    let catalog: Vec<String> = (0..5).map(|i| format!("model-{i}")).collect();
    let mut core = ArbiterCore::new(2, []);
    core.sync_catalog(&catalog);

    let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for step in 0..1200 {
        let target = &catalog[(next() as usize) % catalog.len()];
        match next() % 7 {
            0..=1 => {
                if !core.try_fast_acquire(target) {
                    let victims = core.plan_evictions(target);
                    for v in &victims {
                        if core.begin_release(v) {
                            // Simulate an out-of-band probe observing stale Loaded mid-release
                            let st = core.sync_probed_state(v, ResidencyState::Loaded);
                            assert_eq!(
                                st,
                                ResidencyState::Releasing,
                                "step {step}: stale Loaded probe must not override Releasing"
                            );
                            assert!(!core.try_fast_acquire(v));
                            core.mark_evicted(v);
                        }
                    }
                    core.commit_acquire(target);
                }
            }
            2 => {
                if core.inflight_count(target) > 0 {
                    core.release_inflight(target);
                }
            }
            3 => {
                let _ = core.begin_release(target);
            }
            4 => {
                if core.states[target] == ResidencyState::Releasing {
                    if next().is_multiple_of(2) {
                        core.abort_release(target);
                    } else {
                        core.mark_evicted(target);
                    }
                }
            }
            _ => {
                let probed = match next() % 3 {
                    0 => ResidencyState::Loaded,
                    1 => ResidencyState::Released,
                    _ => ResidencyState::Stopped,
                };
                let was_releasing = core.states[target] == ResidencyState::Releasing;
                let had_inflight = core.inflight_count(target) > 0;
                let after = core.sync_probed_state(target, probed);
                if was_releasing && probed == ResidencyState::Loaded {
                    assert_eq!(
                        after,
                        ResidencyState::Releasing,
                        "step {step}: Releasing reverted to {after:?}"
                    );
                }
                if had_inflight {
                    assert_eq!(
                        after,
                        ResidencyState::Loaded,
                        "step {step}: inflight model demoted to {after:?}"
                    );
                }
            }
        }

        // Global invariants after every single transition
        for m in &catalog {
            if core.inflight_count(m) > 0 {
                assert_eq!(
                    core.states[m],
                    ResidencyState::Loaded,
                    "step {step}: inflight model {m} not Loaded"
                );
            }
            if core.states[m] == ResidencyState::Releasing {
                assert_eq!(
                    core.inflight_count(m),
                    0,
                    "step {step}: Releasing model {m} has inflight > 0"
                );
            }
        }
    }
}
