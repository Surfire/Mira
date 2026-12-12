use std::collections::{HashMap, HashSet};

use anyhow::{Result, anyhow};

use crate::config::MiraConfig;
use crate::nodes::{
    KIND_COLAB_GATE, KIND_LOCAL_MAC, KIND_REMOTE_SSH, MAC_LOCAL_ID, active_colab_gate_node,
    active_remote_ssh_node, canonical_node_kind,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteModality {
    Image,
    Video,
    Workflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RouteTarget {
    MacLocal,
    RemoteSsh(String),
    Colab(String),
}

impl RouteTarget {
    pub fn node_id(&self) -> &str {
        match self {
            Self::MacLocal => MAC_LOCAL_ID,
            Self::RemoteSsh(id) | Self::Colab(id) => id.as_str(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteDecision {
    pub target: RouteTarget,
    pub used_fallback: bool,
    pub fallback_from: Option<String>,
}

/// Cohesive capability-based compute node router.
///
/// Precedence:
/// 1. Explicit `req_node` (supports `mac_local`, `colab`, any configured `remote_ssh` node ID, or legacy aliases).
/// 2. Explicit `colab/` model prefix when `req_node` is omitted.
/// 3. `RoutingConfig` (`default_image_node` / `default_video_node` / `default_workflow_node`, then
///    non-Colab entries of `image_default` / `video_default` so default config never silently spends Colab CU).
/// 4. Active enabled `remote_ssh` node fallback.
///
/// If the selected primary node is disabled or known unreachable, follows `NodeConfig.fallback_node`
/// with cycle detection while NEVER silently jumping to Colab unless Colab was explicitly configured
/// as the `fallback_node` (or explicitly requested).
pub struct CapabilityRouter;

impl CapabilityRouter {
    /// Returns true if a request explicitly targets Colab via node name or `colab/` model prefix.
    pub fn is_explicit_colab_request(node: Option<&str>, model: Option<&str>) -> bool {
        if let Some(n) = node.map(str::trim).filter(|s| !s.is_empty()) {
            let lower = n.to_ascii_lowercase();
            return matches!(lower.as_str(), "colab" | "colab_gate" | "colab-gate");
        }
        model.is_some_and(|m| m.trim().to_ascii_lowercase().starts_with("colab/"))
    }

    /// Resolve a target node with an optional reachability map (`node_id -> is_reachable`).
    /// Nodes absent from `reachability` are assumed reachable if enabled in `cfg`.
    pub fn resolve(
        cfg: &MiraConfig,
        modality: RouteModality,
        req_node: Option<&str>,
        req_model: Option<&str>,
        reachability: &HashMap<String, bool>,
    ) -> Result<RouteDecision> {
        let explicit_node = req_node.map(str::trim).filter(|s| !s.is_empty());

        // 1. Explicit `req.node`
        if let Some(raw_node) = explicit_node {
            return Self::resolve_named_with_fallback(cfg, modality, raw_node, reachability, true);
        }

        // 2. Explicit `colab/` model prefix (only when req.node was omitted)
        if Self::is_explicit_colab_request(None, req_model) {
            return Self::resolve_named_with_fallback(cfg, modality, "colab", reachability, true);
        }

        // 3. Explicit single-node routing defaults from `[routing]`
        let configured_default = match modality {
            RouteModality::Image => cfg.routing.default_image_node.as_deref(),
            RouteModality::Video => cfg.routing.default_video_node.as_deref(),
            RouteModality::Workflow => cfg.routing.default_workflow_node.as_deref(),
        }
        .map(str::trim)
        .filter(|s| !s.is_empty());

        if let Some(default_id) = configured_default {
            return Self::resolve_named_with_fallback(
                cfg,
                modality,
                default_id,
                reachability,
                true,
            );
        }

        // 4. Legacy priority arrays (`image_default` / `video_default`) — NEVER silently consume Colab CU!
        let legacy_list: &[String] = match modality {
            RouteModality::Image => &cfg.routing.image_default,
            RouteModality::Video => &cfg.routing.video_default,
            RouteModality::Workflow => &[],
        };
        for candidate in legacy_list {
            let trimmed = candidate.trim();
            if trimmed.is_empty() {
                continue;
            }
            if Self::is_colab_node_ref(cfg, trimmed) {
                continue;
            }
            if let Ok(decision) =
                Self::resolve_named_with_fallback(cfg, modality, trimmed, reachability, false)
            {
                return Ok(decision);
            }
        }

        // 5. Fallback to active enabled `remote_ssh` node (preserving legacy WSL default behavior)
        if let Some((ssh_id, _)) = active_remote_ssh_node(cfg) {
            return Self::resolve_named_with_fallback(cfg, modality, &ssh_id, reachability, false);
        }

        // If a disabled `wsl_cuda` (or other remote_ssh node) has an explicit `fallback_node`, honor it
        if let Some(wsl_cfg) = cfg.nodes.get("wsl_cuda")
            && let Some(ref fb) = wsl_cfg.fallback_node
            && !fb.trim().is_empty()
        {
            let mut dec =
                Self::resolve_named_with_fallback(cfg, modality, fb.trim(), reachability, true)?;
            dec.used_fallback = true;
            dec.fallback_from = Some("wsl_cuda".to_string());
            return Ok(dec);
        }

        Err(anyhow!(
            "no enabled compute node available for {:?}; enable a remote_ssh node in mira.toml or specify node explicitly",
            modality
        ))
    }

    fn is_colab_node_ref(cfg: &MiraConfig, raw: &str) -> bool {
        let lower = raw.trim().to_ascii_lowercase();
        if matches!(lower.as_str(), "colab" | "colab_gate" | "colab-gate") {
            return true;
        }
        cfg.nodes
            .iter()
            .find(|(id, _)| id.eq_ignore_ascii_case(&lower))
            .is_some_and(|(_, n)| canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE))
    }

    fn resolve_named_with_fallback(
        cfg: &MiraConfig,
        modality: RouteModality,
        start_raw: &str,
        reachability: &HashMap<String, bool>,
        allow_colab: bool,
    ) -> Result<RouteDecision> {
        let current = start_raw.trim().to_string();
        let mut visited: HashSet<String> = HashSet::new();
        let mut fallback_from: Option<String> = None;

        {
            let lower = current.to_ascii_lowercase();
            if !visited.insert(lower.clone()) {
                return Err(anyhow!(
                    "fallback_node cycle detected while routing '{start_raw}'"
                ));
            }

            // Local Mac target
            if matches!(
                lower.as_str(),
                "mac" | "mac_local" | "mac_mlx" | "local_mac"
            ) {
                if modality == RouteModality::Workflow {
                    return Err(anyhow!(
                        "node 'mac_local' does not support remote PEP 723 workflows"
                    ));
                }
                return Ok(RouteDecision {
                    target: RouteTarget::MacLocal,
                    used_fallback: fallback_from.is_some(),
                    fallback_from,
                });
            }

            // Look up configured node entry (exact or case-insensitive)
            let matched = cfg
                .nodes
                .get(&current)
                .map(|n| (current.clone(), n))
                .or_else(|| {
                    cfg.nodes
                        .iter()
                        .find(|(id, _)| id.eq_ignore_ascii_case(&lower))
                        .map(|(id, n)| (id.clone(), n))
                })
                .or_else(|| {
                    if matches!(lower.as_str(), "wsl" | "wsl_cuda" | "remote_ssh") {
                        cfg.nodes
                            .iter()
                            .find(|(_, n)| {
                                n.enabled && canonical_node_kind(&n.kind) == Some(KIND_REMOTE_SSH)
                            })
                            .map(|(id, n)| (id.clone(), n))
                    } else if matches!(lower.as_str(), "colab" | "colab_gate" | "colab-gate") {
                        active_colab_gate_node(cfg)
                            .and_then(|(id, _)| cfg.nodes.get(&id).map(|n| (id, n)))
                            .or_else(|| {
                                cfg.nodes
                                    .iter()
                                    .find(|(_, n)| {
                                        canonical_node_kind(&n.kind) == Some(KIND_COLAB_GATE)
                                    })
                                    .map(|(id, n)| (id.clone(), n))
                            })
                    } else {
                        None
                    }
                });

            let Some((node_id, node_cfg)) = matched else {
                // Unknown node ID
                if matches!(lower.as_str(), "colab" | "colab_gate" | "colab-gate") {
                    if !allow_colab {
                        return Err(anyhow!("Colab gate requires explicit opt-in"));
                    }
                    if let Some((cid, _)) = active_colab_gate_node(cfg) {
                        return Ok(RouteDecision {
                            target: RouteTarget::Colab(cid),
                            used_fallback: fallback_from.is_some(),
                            fallback_from,
                        });
                    }
                    return Err(anyhow!("Colab gate node is disabled in mira.toml"));
                }
                return Err(anyhow!("unknown compute node '{current}'"));
            };

            let kind = canonical_node_kind(&node_cfg.kind).unwrap_or(node_cfg.kind.as_str());
            let reachable = reachability.get(&node_id).copied().unwrap_or(true);
            let available = node_cfg.enabled && reachable;

            match kind {
                KIND_LOCAL_MAC => {
                    if modality == RouteModality::Workflow {
                        return Err(anyhow!(
                            "node '{node_id}' (local_mac) does not support remote PEP 723 workflows"
                        ));
                    }
                    Ok(RouteDecision {
                        target: RouteTarget::MacLocal,
                        used_fallback: fallback_from.is_some(),
                        fallback_from,
                    })
                }
                KIND_REMOTE_SSH => {
                    let has_host = node_cfg
                        .ssh_host
                        .as_deref()
                        .is_some_and(|h| !h.trim().is_empty());
                    if available && has_host {
                        return Ok(RouteDecision {
                            target: RouteTarget::RemoteSsh(node_id),
                            used_fallback: fallback_from.is_some(),
                            fallback_from,
                        });
                    }
                    if let Some(fb) = node_cfg
                        .fallback_node
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        if fallback_from.is_none() {
                            fallback_from = Some(node_id.clone());
                        }
                        // Explicit `fallback_node` on the primary node is an explicit user configuration.
                        return Self::resolve_fallback_step(
                            cfg,
                            modality,
                            fb,
                            reachability,
                            visited,
                            fallback_from,
                        );
                    }
                    if !node_cfg.enabled {
                        return Err(anyhow!(
                            "remote SSH node '{node_id}' is disabled in mira.toml"
                        ));
                    }
                    if !has_host {
                        return Err(anyhow!("nodes.{node_id}.ssh_host is not configured"));
                    }
                    Err(anyhow!("remote SSH node '{node_id}' is unreachable"))
                }
                KIND_COLAB_GATE => {
                    if modality == RouteModality::Workflow {
                        return Err(anyhow!(
                            "Colab gate node '{node_id}' does not support PEP 723 workflows"
                        ));
                    }
                    if !allow_colab {
                        return Err(anyhow!(
                            "refusing to implicitly route to Colab node '{node_id}' without explicit opt-in"
                        ));
                    }
                    if available {
                        return Ok(RouteDecision {
                            target: RouteTarget::Colab(node_id),
                            used_fallback: fallback_from.is_some(),
                            fallback_from,
                        });
                    }
                    if let Some(fb) = node_cfg
                        .fallback_node
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        if fallback_from.is_none() {
                            fallback_from = Some(node_id.clone());
                        }
                        return Self::resolve_fallback_step(
                            cfg,
                            modality,
                            fb,
                            reachability,
                            visited,
                            fallback_from,
                        );
                    }
                    if !node_cfg.enabled {
                        return Err(anyhow!(
                            "Colab gate node '{node_id}' is disabled in mira.toml"
                        ));
                    }
                    Err(anyhow!("Colab gate node '{node_id}' is unreachable"))
                }
                other => Err(anyhow!("unsupported node kind '{other}' for '{node_id}'")),
            }
        }
    }

    fn resolve_fallback_step(
        cfg: &MiraConfig,
        modality: RouteModality,
        next_node: &str,
        reachability: &HashMap<String, bool>,
        mut visited: HashSet<String>,
        fallback_from: Option<String>,
    ) -> Result<RouteDecision> {
        let mut current = next_node.trim().to_string();
        loop {
            let lower = current.to_ascii_lowercase();
            if !visited.insert(lower.clone()) {
                return Err(anyhow!("fallback_node cycle detected at '{current}'"));
            }
            if matches!(
                lower.as_str(),
                "mac" | "mac_local" | "mac_mlx" | "local_mac"
            ) {
                if modality == RouteModality::Workflow {
                    return Err(anyhow!(
                        "fallback node 'mac_local' does not support remote PEP 723 workflows"
                    ));
                }
                return Ok(RouteDecision {
                    target: RouteTarget::MacLocal,
                    used_fallback: true,
                    fallback_from,
                });
            }
            let Some((node_id, node_cfg)) = cfg
                .nodes
                .iter()
                .find(|(id, _)| id.eq_ignore_ascii_case(&lower))
                .map(|(id, n)| (id.clone(), n))
            else {
                return Err(anyhow!("fallback_node '{current}' not found in mira.toml"));
            };
            let kind = canonical_node_kind(&node_cfg.kind).unwrap_or(node_cfg.kind.as_str());
            let reachable = reachability.get(&node_id).copied().unwrap_or(true);
            let available = node_cfg.enabled && reachable;
            match kind {
                KIND_LOCAL_MAC => {
                    if modality == RouteModality::Workflow {
                        return Err(anyhow!(
                            "fallback node '{node_id}' does not support remote PEP 723 workflows"
                        ));
                    }
                    return Ok(RouteDecision {
                        target: RouteTarget::MacLocal,
                        used_fallback: true,
                        fallback_from,
                    });
                }
                KIND_REMOTE_SSH => {
                    let has_host = node_cfg
                        .ssh_host
                        .as_deref()
                        .is_some_and(|h| !h.trim().is_empty());
                    if available && has_host {
                        return Ok(RouteDecision {
                            target: RouteTarget::RemoteSsh(node_id),
                            used_fallback: true,
                            fallback_from,
                        });
                    }
                }
                KIND_COLAB_GATE if modality != RouteModality::Workflow && available => {
                    return Ok(RouteDecision {
                        target: RouteTarget::Colab(node_id),
                        used_fallback: true,
                        fallback_from,
                    });
                }
                _ => {}
            }
            if let Some(fb) = node_cfg
                .fallback_node
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                current = fb.to_string();
                continue;
            }
            return Err(anyhow!(
                "fallback node '{node_id}' is unavailable (enabled={}, reachable={reachable})",
                node_cfg.enabled
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NodeConfig;

    fn ssh_node(host: &str, enabled: bool, fallback: Option<&str>) -> NodeConfig {
        NodeConfig {
            enabled,
            kind: KIND_REMOTE_SSH.to_string(),
            ssh_host: Some(host.to_string()),
            fallback_node: fallback.map(ToString::to_string),
            ..Default::default()
        }
    }

    fn colab_node(enabled: bool, fallback: Option<&str>) -> NodeConfig {
        NodeConfig {
            enabled,
            kind: KIND_COLAB_GATE.to_string(),
            base_url: Some("http://127.0.0.1:18788".to_string()),
            fallback_node: fallback.map(ToString::to_string),
            ..Default::default()
        }
    }

    #[test]
    fn routes_explicit_multi_ssh_nodes_independently() {
        let mut cfg = MiraConfig::default();
        cfg.nodes
            .insert("wsl_cuda".into(), ssh_node("wsl-box", true, None));
        cfg.nodes
            .insert("rtx_lab".into(), ssh_node("lab-4090", true, None));
        let health = HashMap::new();

        let d1 =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("rtx_lab"), None, &health)
                .unwrap();
        assert_eq!(d1.target, RouteTarget::RemoteSsh("rtx_lab".into()));
        assert!(!d1.used_fallback);

        let d2 = CapabilityRouter::resolve(
            &cfg,
            RouteModality::Workflow,
            Some("rtx_lab"),
            None,
            &health,
        )
        .unwrap();
        assert_eq!(d2.target, RouteTarget::RemoteSsh("rtx_lab".into()));

        let d3 =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("mac_local"), None, &health)
                .unwrap();
        assert_eq!(d3.target, RouteTarget::MacLocal);
    }

    #[test]
    fn honors_routing_config_default_nodes() {
        let mut cfg = MiraConfig::default();
        cfg.nodes
            .insert("wsl_cuda".into(), ssh_node("wsl-box", true, None));
        cfg.nodes
            .insert("rtx_lab".into(), ssh_node("lab-4090", true, None));
        cfg.routing.default_image_node = Some("rtx_lab".into());
        cfg.routing.default_video_node = Some("mac_local".into());
        cfg.routing.default_workflow_node = Some("rtx_lab".into());

        let health = HashMap::new();
        assert_eq!(
            CapabilityRouter::resolve(&cfg, RouteModality::Image, None, None, &health)
                .unwrap()
                .target,
            RouteTarget::RemoteSsh("rtx_lab".into())
        );
        assert_eq!(
            CapabilityRouter::resolve(&cfg, RouteModality::Video, None, None, &health)
                .unwrap()
                .target,
            RouteTarget::MacLocal
        );
        assert_eq!(
            CapabilityRouter::resolve(&cfg, RouteModality::Workflow, None, None, &health)
                .unwrap()
                .target,
            RouteTarget::RemoteSsh("rtx_lab".into())
        );
    }

    #[test]
    fn falls_back_when_primary_remote_node_unreachable_or_disabled() {
        let mut cfg = MiraConfig::default();
        cfg.nodes.insert(
            "wsl_cuda".into(),
            ssh_node("wsl-box", true, Some("rtx_lab")),
        );
        cfg.nodes.insert(
            "rtx_lab".into(),
            ssh_node("lab-4090", true, Some("mac_local")),
        );

        let mut health = HashMap::new();
        health.insert("wsl_cuda".to_string(), false);

        let d1 =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("wsl_cuda"), None, &health)
                .unwrap();
        assert_eq!(d1.target, RouteTarget::RemoteSsh("rtx_lab".into()));
        assert!(d1.used_fallback);
        assert_eq!(d1.fallback_from.as_deref(), Some("wsl_cuda"));

        // Chained fallback: wsl_cuda -> rtx_lab -> mac_local
        health.insert("rtx_lab".to_string(), false);
        let d2 =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("wsl_cuda"), None, &health)
                .unwrap();
        assert_eq!(d2.target, RouteTarget::MacLocal);
        assert!(d2.used_fallback);
        assert_eq!(d2.fallback_from.as_deref(), Some("wsl_cuda"));
    }

    #[test]
    fn detects_fallback_cycles_cleanly() {
        let mut cfg = MiraConfig::default();
        cfg.nodes
            .insert("node_a".into(), ssh_node("a", false, Some("node_b")));
        cfg.nodes
            .insert("node_b".into(), ssh_node("b", false, Some("node_a")));

        let err = CapabilityRouter::resolve(
            &cfg,
            RouteModality::Image,
            Some("node_a"),
            None,
            &HashMap::new(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("cycle"), "got: {err}");
    }

    #[test]
    fn never_silently_consumes_colab_cu_without_explicit_opt_in() {
        let mut cfg = MiraConfig::default();
        cfg.nodes
            .insert("wsl_cuda".into(), ssh_node("wsl-box", true, None));
        cfg.nodes
            .insert("colab".into(), colab_node(true, Some("wsl_cuda")));
        // Legacy example config puts colab first in video_default!
        cfg.routing.video_default = vec!["colab".into(), "wsl_cuda".into()];
        let health = HashMap::new();

        // Implicit default must skip colab and pick wsl_cuda
        let implicit =
            CapabilityRouter::resolve(&cfg, RouteModality::Video, None, None, &health).unwrap();
        assert_eq!(implicit.target, RouteTarget::RemoteSsh("wsl_cuda".into()));

        // Even when wsl_cuda is disabled, implicit dispatch must NOT silently wake Colab!
        cfg.nodes.get_mut("wsl_cuda").unwrap().enabled = false;
        assert!(
            CapabilityRouter::resolve(&cfg, RouteModality::Video, None, None, &health).is_err()
        );

        // Explicit model prefix `colab/...` DOES route to Colab
        let by_model = CapabilityRouter::resolve(
            &cfg,
            RouteModality::Video,
            None,
            Some("colab/sulphur-3"),
            &health,
        )
        .unwrap();
        assert_eq!(by_model.target, RouteTarget::Colab("colab".into()));

        // Explicit `req.node = Some("colab")` DOES route to Colab
        let by_node =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("colab"), None, &health)
                .unwrap();
        assert_eq!(by_node.target, RouteTarget::Colab("colab".into()));

        // Explicit `routing.default_video_node = Some("colab")` DOES route to Colab
        cfg.routing.default_video_node = Some("colab".into());
        let by_cfg =
            CapabilityRouter::resolve(&cfg, RouteModality::Video, None, None, &health).unwrap();
        assert_eq!(by_cfg.target, RouteTarget::Colab("colab".into()));
    }

    #[test]
    fn routes_explicit_multi_colab_nodes_without_crosstalk_and_keeps_cu_policy() {
        let mut cfg = MiraConfig::default();
        cfg.nodes
            .insert("wsl_cuda".into(), ssh_node("wsl-box", true, None));
        cfg.nodes.insert("colab_a".into(), colab_node(true, None));
        cfg.nodes.insert("colab_b".into(), colab_node(true, None));
        cfg.routing.image_default = vec!["colab_a".into(), "colab_b".into(), "wsl_cuda".into()];
        let health = HashMap::new();

        // Implicit routing still skips ALL colab_gate nodes so CU is never spent silently
        let implicit =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, None, None, &health).unwrap();
        assert_eq!(implicit.target, RouteTarget::RemoteSsh("wsl_cuda".into()));

        // Explicit targeting A vs B preserves exact node ID
        let to_a =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("colab_a"), None, &health)
                .unwrap();
        assert_eq!(to_a.target, RouteTarget::Colab("colab_a".into()));

        let to_b =
            CapabilityRouter::resolve(&cfg, RouteModality::Video, Some("colab_b"), None, &health)
                .unwrap();
        assert_eq!(to_b.target, RouteTarget::Colab("colab_b".into()));

        // Disabling colab_a makes implicit `colab/...` model alias pick enabled colab_b,
        // while explicitly requesting disabled colab_a fails cleanly instead of silently hopping
        cfg.nodes.get_mut("colab_a").unwrap().enabled = false;
        let by_prefix = CapabilityRouter::resolve(
            &cfg,
            RouteModality::Image,
            None,
            Some("colab/minimax-h3-image"),
            &health,
        )
        .unwrap();
        assert_eq!(by_prefix.target, RouteTarget::Colab("colab_b".into()));

        let disabled_a =
            CapabilityRouter::resolve(&cfg, RouteModality::Image, Some("colab_a"), None, &health)
                .unwrap_err();
        assert!(
            disabled_a.to_string().contains("colab_a")
                && disabled_a.to_string().contains("disabled"),
            "got: {disabled_a}"
        );
    }
}
