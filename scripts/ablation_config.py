"""
ablation_config.py

Defines feature ablation configurations for
LightGBM legal document retrieval experiments.
"""

from scripts.build_fusion_features import FEATURE_COLUMNS

CROSS_ENCODER_FEATURES = ["cross_encoder_score"]
LLM_FEATURES = ["llm_score", "llm_judged", "llm_valid"]

ABLATION_CONFIGS = {
    "full": [],
    "no_cross_encoder": CROSS_ENCODER_FEATURES,
    "no_llm": LLM_FEATURES,
    "traditional_only": CROSS_ENCODER_FEATURES + LLM_FEATURES
}

def get_excluded_features(configuration):
    """Returns features excluded by ablation configuration."""
    if configuration not in ABLATION_CONFIGS:
        raise ValueError(f"Unknown ablation configuration: {configuration}")

    excluded = list(ABLATION_CONFIGS[configuration])
    unknown = set(excluded) - set(FEATURE_COLUMNS)

    if unknown:
        raise ValueError(f"Unknown excluded features: {unknown}")

    return excluded

def get_active_features(configuration):
    """Return features available to the ablation model."""
    excluded = set(get_excluded_features(configuration))

    return [
        feature
        for feature in FEATURE_COLUMNS
        if feature not in excluded
    ]

def main():
    print("Available ablation configurations:")

    for configuration in ABLATION_CONFIGS:
        active = get_active_features(configuration)
        excluded = get_excluded_features(configuration)

        print(f"\nConfiguration: {configuration}")
        print(f"Active features: {len(active)}")
        print(f"Excluded features: {len(excluded)}")

        if excluded:
            for feature in excluded:
                print(f"  - {feature}")
        else:
            print("  None")

if __name__ == "__main__":
    main()