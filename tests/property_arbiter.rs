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
    core.mark_evicted("m1");

    let removed = core.sync_catalog(&["m2".into()]);
    assert_eq!(removed, vec!["m1".to_string()]);
    assert!(!core.is_pinned("m1"));
    assert!(!core.states.contains_key("m1"));

    // Pin intent survives transient omission when the model reappears later.
    core.sync_catalog(&["m1".into(), "m2".into()]);
    assert!(core.is_pinned("m1"));
    assert_eq!(core.states["m1"], ResidencyState::Stopped);
}

#[test]
fn property_transient_catalog_omissions_preserve_inflight_and_pin_intent() {
    let full_catalog: Vec<String> = (0..5).map(|i| format!("model-{i}")).collect();
    let mut core = ArbiterCore::new(2, ["model-0".to_string(), "model-1".to_string()]);
    core.sync_catalog(&full_catalog);

    let mut rng: u64 = 0xA5A5_1234_5678_9ABC;
    let mut next = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };

    for step in 0..800 {
        let target = &full_catalog[(next() as usize) % full_catalog.len()];
        match next() % 6 {
            0..=1 => {
                if !core.is_retiring(target)
                    && core.states.contains_key(target)
                    && !core.try_fast_acquire(target)
                {
                    let victims = core.plan_evictions(target);
                    for v in &victims {
                        assert_eq!(
                            core.inflight_count(v),
                            0,
                            "step {step}: evicted inflight {v}"
                        );
                        assert!(!core.is_pinned(v), "step {step}: evicted pinned {v}");
                        if core.begin_release(v) {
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
                // Transiently omit a random subset of models from discovery.
                let subset: Vec<String> = full_catalog
                    .iter()
                    .filter(|_| !next().is_multiple_of(3))
                    .cloned()
                    .collect();
                let inflight_before: Vec<(String, usize, bool)> = full_catalog
                    .iter()
                    .filter(|m| core.inflight_count(m) > 0)
                    .map(|m| (m.clone(), core.inflight_count(m), core.is_pinned(m)))
                    .collect();

                core.sync_catalog(&subset);

                for (m, cnt, was_pinned) in inflight_before {
                    assert_eq!(
                        core.inflight_count(&m),
                        cnt,
                        "step {step}: transient omission lost inflight count for {m}"
                    );
                    assert_eq!(
                        core.is_pinned(&m),
                        was_pinned,
                        "step {step}: transient omission lost pin for inflight {m}"
                    );
                    assert!(
                        !core.can_manual_release(&m),
                        "step {step}: inflight {m} became manually releasable"
                    );
                    if !subset.contains(&m) {
                        assert!(core.is_retiring(&m));
                        assert!(!core.try_fast_acquire(&m));
                    }
                }
            }
            4 => {
                // Restore full catalog: pinned_intent must restore pins on all intended models.
                core.sync_catalog(&full_catalog);
                for m in &full_catalog {
                    assert!(!core.is_retiring(m));
                    assert_eq!(
                        core.is_pinned(m),
                        core.pinned_intent.contains(m),
                        "step {step}: pin mismatch for {m} after full catalog restore"
                    );
                }
            }
            _ => {
                if core.states.get(target) == Some(&ResidencyState::Loaded)
                    && core.inflight_count(target) == 0
                    && core.begin_release(target)
                {
                    core.mark_evicted(target);
                }
            }
        }

        for m in &full_catalog {
            if core.inflight_count(m) > 0 {
                assert_eq!(
                    core.states.get(m),
                    Some(&ResidencyState::Loaded),
                    "step {step}: inflight {m} must remain Loaded"
                );
            }
        }
    }
}

#[test]
fn property_max_hot_pinned_controlled_overflow_invariant() {
    // Confirmed Decision #2: when pinned/inflight models saturate max_hot,
    // evict every unpinned idle model first, never evict pinned or inflight models,
    // and permit controlled overflow above max_hot until unpinned/idle models exist to reclaim.
    let catalog: Vec<String> = vec![
        "p1".into(),
        "p2".into(),
        "u1".into(),
        "u2".into(),
        "u3".into(),
    ];
    let mut core = ArbiterCore::new(2, ["p1".to_string(), "p2".to_string()]);
    core.sync_catalog(&catalog);

    // Load both pinned models -> fills max_hot = 2.
    for m in ["p1", "p2"] {
        core.commit_acquire(m);
        core.release_inflight(m);
    }
    assert_eq!(core.hot_count(), 2);

    // Loading u1 overflows to 3 because both p1 and p2 are pinned.
    assert!(core.plan_evictions("u1").is_empty());
    core.commit_acquire("u1");
    core.release_inflight("u1");
    assert_eq!(core.hot_count(), 3);

    // Loading u2 MUST evict u1 (only unpinned idle model), never p1 or p2.
    let victims = core.plan_evictions("u2");
    assert_eq!(victims, vec!["u1".to_string()]);
    for v in &victims {
        assert!(!core.is_pinned(v));
        assert_eq!(core.inflight_count(v), 0);
        core.mark_evicted(v);
    }
    core.commit_acquire("u2");
    assert_eq!(core.hot_count(), 3);

    // While u2 is still inflight, loading u3 overflows to 4 (zero unpinned idle models exist).
    assert!(core.plan_evictions("u3").is_empty());
    core.commit_acquire("u3");
    core.release_inflight("u3");
    core.release_inflight("u2");
    assert_eq!(core.hot_count(), 4);

    // Once u2 and u3 are idle and p2 is unpinned, acquiring u1 evicts down to max_hot=2!
    assert!(core.set_pinned("p2", false));
    let victims_reclaim = core.plan_evictions("u1");
    assert_eq!(victims_reclaim.len(), 3);
    assert!(!victims_reclaim.contains(&"p1".to_string()));
    for v in &victims_reclaim {
        core.mark_evicted(v);
    }
    core.commit_acquire("u1");
    assert_eq!(core.hot_count(), 2);
    assert_eq!(core.states["p1"], ResidencyState::Loaded);
    assert_eq!(core.states["u1"], ResidencyState::Loaded);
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
