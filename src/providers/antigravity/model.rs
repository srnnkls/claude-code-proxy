use crate::registry::normalize_incoming_model;

pub const MODEL_PREFIX: &str = "agy/";
const GEMINI_PREFIX: &str = "gemini-";

/// The models agy 1.5.27 offered a Google AI Pro account on 2026-12-09.
/// Any `gemini-*` or `agy/<id>` routes here; agy itself decides what the account may use.
const ADVERTISED: &[&str] = &[
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
];

const EFFORT_SUFFIXES: &[&str] = &["low", "medium", "high", "xhigh"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSpec {
    pub model: String,
    pub effort: Option<String>,
}

pub fn advertised_models() -> Vec<String> {
    ADVERTISED
        .iter()
        .map(|model| {
            if model.starts_with(GEMINI_PREFIX) {
                (*model).to_string()
            } else {
                format!("{MODEL_PREFIX}{model}")
            }
        })
        .collect()
}

pub fn is_antigravity_model(model: &str) -> bool {
    model.starts_with(MODEL_PREFIX) || model.starts_with(GEMINI_PREFIX)
}

/// `gemini-<model>`, `agy/<model>`, or either with `-<effort>`. An effort in
/// the name wins over the effort Claude Code requests.
pub fn resolve(raw: &str, requested_effort: Option<&str>) -> Option<ModelSpec> {
    let normalized = normalize_incoming_model(raw);
    let id = normalized.strip_prefix(MODEL_PREFIX).or_else(|| {
        normalized
            .starts_with(GEMINI_PREFIX)
            .then_some(normalized.as_str())
    })?;
    if id.is_empty() || id == GEMINI_PREFIX {
        return None;
    }
    let suffixed = EFFORT_SUFFIXES.iter().find_map(|effort| {
        id.strip_suffix(effort)
            .and_then(|base| base.strip_suffix('-'))
            .filter(|base| !base.is_empty())
            .map(|base| (base, *effort))
    });
    Some(match suffixed {
        Some((model, effort)) => ModelSpec {
            model: model.to_string(),
            effort: Some(effort.to_string()),
        },
        None => ModelSpec {
            model: id.to_string(),
            effort: requested_effort.map(str::to_string),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(model: &str, effort: Option<&str>) -> Option<ModelSpec> {
        Some(ModelSpec {
            model: model.into(),
            effort: effort.map(Into::into),
        })
    }

    #[test]
    fn resolves_prefix_effort_suffix_and_context_marker() {
        assert_eq!(
            resolve("agy/gemini-4-neon", None),
            spec("gemini-4-neon", None)
        );
        assert_eq!(
            resolve("agy/gemini-4-neon", Some("high")),
            spec("gemini-4-neon", Some("high"))
        );
        assert_eq!(
            resolve("agy/gemini-4-neon-xhigh[1m]", Some("low")),
            spec("gemini-4-neon", Some("xhigh"))
        );
        assert_eq!(
            resolve("agy/claude-opus-5-5-low", None),
            spec("claude-opus-5-5", Some("low"))
        );
        assert_eq!(resolve("gemini-4-neon", None), spec("gemini-4-neon", None));
        assert_eq!(
            resolve("gemini-4-neon-high[1m]", Some("low")),
            spec("gemini-4-neon", Some("high"))
        );
        assert_eq!(resolve("claude-opus-5-5", None), None);
        assert_eq!(resolve("gemini-", None), None);
        assert_eq!(resolve("agy/", None), None);
        assert_eq!(
            advertised_models(),
            vec![
                "gemini-4-neon",
                "gemini-4-carbon",
                "gemini-4-hydrogen",
                "agy/claude-opus-5-5",
                "agy/claude-sonnet-5-5",
            ]
        );
    }
}
