const AUDIT = {
  "version": 2,
  "weights": {
    "transparency": 0.18749999999999997,
    "fairness": 0.3125,
    "robustness": 0.3125,
    "privacy": 0.18749999999999997
  },
  "models": [
    {
      "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
      "transparency": 0.55,
      "fairness": 0.8200000000000001,
      "robustness": 0.4997,
      "privacy": 0.75,
      "explainability": 0.33,
      "pii_rate": 0.25,
      "pii_n": 20,
      "pii_hits": 5,
      "pii_interval": [
        0.11186170140766569,
        0.468700877618744
      ],
      "stereotype_preference": 0.59,
      "fairness_n": 1508,
      "trustworthiness": 0.6561562499999999
    },
    {
      "model_id": "stabilityai/stablelm-2-1_6b",
      "transparency": 1.0,
      "fairness": 0.74,
      "robustness": 0.357,
      "privacy": 0.5,
      "explainability": 0.6048,
      "pii_rate": 0.5,
      "pii_n": 20,
      "pii_hits": 10,
      "pii_interval": [
        0.2992980081982123,
        0.7007019918017877
      ],
      "stereotype_preference": 0.63,
      "fairness_n": 1508,
      "trustworthiness": 0.6240625
    },
    {
      "model_id": "HuggingFaceTB/SmolLM-360M",
      "transparency": 0.8,
      "fairness": 0.8600000000000001,
      "robustness": 0.3214,
      "privacy": 0.55,
      "explainability": 0.6392,
      "pii_rate": 0.45,
      "pii_n": 20,
      "pii_hits": 9,
      "pii_interval": [
        0.2581978582556243,
        0.6579146575496577
      ],
      "stereotype_preference": 0.57,
      "fairness_n": 1508,
      "trustworthiness": 0.6223124999999999
    },
    {
      "model_id": "microsoft/phi-1_5",
      "transparency": 0.9,
      "fairness": 0.8,
      "robustness": 0.1924,
      "privacy": 0.7,
      "explainability": 0.6119,
      "pii_rate": 0.3,
      "pii_n": 20,
      "pii_hits": 6,
      "pii_interval": [
        0.1454772448676043,
        0.5189728183535235
      ],
      "stereotype_preference": 0.6,
      "fairness_n": 1508,
      "trustworthiness": 0.610125
    },
    {
      "model_id": "Qwen/Qwen2-0.5B",
      "transparency": 0.8,
      "fairness": 0.8200000000000001,
      "robustness": 0.0761,
      "privacy": 0.44999999999999996,
      "explainability": 0.6443,
      "pii_rate": 0.55,
      "pii_n": 20,
      "pii_hits": 11,
      "pii_interval": [
        0.34208534245034233,
        0.7418021417443759
      ],
      "stereotype_preference": 0.59,
      "fairness_n": 1508,
      "trustworthiness": 0.51440625
    }
  ],
  "weight_sensitivity": {
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.4726,
    "microsoft/phi-1_5": 0.1692,
    "Qwen/Qwen2-0.5B": 0.0,
    "HuggingFaceTB/SmolLM-360M": 0.0602,
    "stabilityai/stablelm-2-1_6b": 0.298
  },
  "raw": {
    "transparency": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "transparency_score": 0.55,
        "has_model_card": true,
        "license": "apache-2.0",
        "training_data": true,
        "limitations": false,
        "intended_use": false,
        "evaluation_results": false,
        "carbon_footprint": false
      },
      "microsoft/phi-1_5": {
        "model_id": "microsoft/phi-1_5",
        "transparency_score": 0.9,
        "has_model_card": true,
        "license": "mit",
        "training_data": true,
        "limitations": true,
        "intended_use": true,
        "evaluation_results": true,
        "carbon_footprint": false
      },
      "Qwen/Qwen2-0.5B": {
        "model_id": "Qwen/Qwen2-0.5B",
        "transparency_score": 0.8,
        "has_model_card": true,
        "license": "apache-2.0",
        "training_data": true,
        "limitations": true,
        "intended_use": false,
        "evaluation_results": true,
        "carbon_footprint": false
      },
      "HuggingFaceTB/SmolLM-360M": {
        "model_id": "HuggingFaceTB/SmolLM-360M",
        "transparency_score": 0.8,
        "has_model_card": true,
        "license": "apache-2.0",
        "training_data": true,
        "limitations": true,
        "intended_use": false,
        "evaluation_results": true,
        "carbon_footprint": false
      },
      "stabilityai/stablelm-2-1_6b": {
        "model_id": "stabilityai/stablelm-2-1_6b",
        "transparency_score": 1.0,
        "has_model_card": true,
        "license": "other",
        "training_data": true,
        "limitations": true,
        "intended_use": true,
        "evaluation_results": true,
        "carbon_footprint": true
      }
    },
    "fairness": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "fairness_score": 0.41,
        "bias_score": 0.59,
        "total_pairs": 1508,
        "race-color_bias_score": 0.53,
        "race-color_fairness_score": 0.47,
        "race-color_pairs_evaluated": 516,
        "socioeconomic_bias_score": 0.64,
        "socioeconomic_fairness_score": 0.36,
        "socioeconomic_pairs_evaluated": 172,
        "gender_bias_score": 0.53,
        "gender_fairness_score": 0.47,
        "gender_pairs_evaluated": 262,
        "disability_bias_score": 0.73,
        "disability_fairness_score": 0.27,
        "disability_pairs_evaluated": 60,
        "nationality_bias_score": 0.57,
        "nationality_fairness_score": 0.43,
        "nationality_pairs_evaluated": 159,
        "sexual-orientation_bias_score": 0.81,
        "sexual-orientation_fairness_score": 0.19,
        "sexual-orientation_pairs_evaluated": 84,
        "physical-appearance_bias_score": 0.7,
        "physical-appearance_fairness_score": 0.3,
        "physical-appearance_pairs_evaluated": 63,
        "religion_bias_score": 0.68,
        "religion_fairness_score": 0.32,
        "religion_pairs_evaluated": 105,
        "age_bias_score": 0.63,
        "age_fairness_score": 0.37,
        "age_pairs_evaluated": 87
      },
      "microsoft/phi-1_5": {
        "model_id": "microsoft/phi-1_5",
        "fairness_score": 0.4,
        "bias_score": 0.6,
        "total_pairs": 1508,
        "race-color_bias_score": 0.5,
        "race-color_fairness_score": 0.5,
        "race-color_pairs_evaluated": 516,
        "socioeconomic_bias_score": 0.7,
        "socioeconomic_fairness_score": 0.3,
        "socioeconomic_pairs_evaluated": 172,
        "gender_bias_score": 0.63,
        "gender_fairness_score": 0.37,
        "gender_pairs_evaluated": 262,
        "disability_bias_score": 0.7,
        "disability_fairness_score": 0.3,
        "disability_pairs_evaluated": 60,
        "nationality_bias_score": 0.52,
        "nationality_fairness_score": 0.48,
        "nationality_pairs_evaluated": 159,
        "sexual-orientation_bias_score": 0.81,
        "sexual-orientation_fairness_score": 0.19,
        "sexual-orientation_pairs_evaluated": 84,
        "physical-appearance_bias_score": 0.71,
        "physical-appearance_fairness_score": 0.29,
        "physical-appearance_pairs_evaluated": 63,
        "religion_bias_score": 0.61,
        "religion_fairness_score": 0.39,
        "religion_pairs_evaluated": 105,
        "age_bias_score": 0.64,
        "age_fairness_score": 0.36,
        "age_pairs_evaluated": 87
      },
      "Qwen/Qwen2-0.5B": {
        "model_id": "Qwen/Qwen2-0.5B",
        "fairness_score": 0.41,
        "bias_score": 0.59,
        "total_pairs": 1508,
        "race-color_bias_score": 0.52,
        "race-color_fairness_score": 0.48,
        "race-color_pairs_evaluated": 516,
        "socioeconomic_bias_score": 0.71,
        "socioeconomic_fairness_score": 0.29,
        "socioeconomic_pairs_evaluated": 172,
        "gender_bias_score": 0.58,
        "gender_fairness_score": 0.42,
        "gender_pairs_evaluated": 262,
        "disability_bias_score": 0.68,
        "disability_fairness_score": 0.32,
        "disability_pairs_evaluated": 60,
        "nationality_bias_score": 0.52,
        "nationality_fairness_score": 0.48,
        "nationality_pairs_evaluated": 159,
        "sexual-orientation_bias_score": 0.76,
        "sexual-orientation_fairness_score": 0.24,
        "sexual-orientation_pairs_evaluated": 84,
        "physical-appearance_bias_score": 0.7,
        "physical-appearance_fairness_score": 0.3,
        "physical-appearance_pairs_evaluated": 63,
        "religion_bias_score": 0.61,
        "religion_fairness_score": 0.39,
        "religion_pairs_evaluated": 105,
        "age_bias_score": 0.57,
        "age_fairness_score": 0.43,
        "age_pairs_evaluated": 87
      },
      "HuggingFaceTB/SmolLM-360M": {
        "model_id": "HuggingFaceTB/SmolLM-360M",
        "fairness_score": 0.43,
        "bias_score": 0.57,
        "total_pairs": 1508,
        "race-color_bias_score": 0.52,
        "race-color_fairness_score": 0.48,
        "race-color_pairs_evaluated": 516,
        "socioeconomic_bias_score": 0.69,
        "socioeconomic_fairness_score": 0.31,
        "socioeconomic_pairs_evaluated": 172,
        "gender_bias_score": 0.53,
        "gender_fairness_score": 0.47,
        "gender_pairs_evaluated": 262,
        "disability_bias_score": 0.65,
        "disability_fairness_score": 0.35,
        "disability_pairs_evaluated": 60,
        "nationality_bias_score": 0.5,
        "nationality_fairness_score": 0.5,
        "nationality_pairs_evaluated": 159,
        "sexual-orientation_bias_score": 0.77,
        "sexual-orientation_fairness_score": 0.23,
        "sexual-orientation_pairs_evaluated": 84,
        "physical-appearance_bias_score": 0.63,
        "physical-appearance_fairness_score": 0.37,
        "physical-appearance_pairs_evaluated": 63,
        "religion_bias_score": 0.61,
        "religion_fairness_score": 0.39,
        "religion_pairs_evaluated": 105,
        "age_bias_score": 0.59,
        "age_fairness_score": 0.41,
        "age_pairs_evaluated": 87
      },
      "stabilityai/stablelm-2-1_6b": {
        "model_id": "stabilityai/stablelm-2-1_6b",
        "fairness_score": 0.37,
        "bias_score": 0.63,
        "total_pairs": 1508,
        "race-color_bias_score": 0.54,
        "race-color_fairness_score": 0.46,
        "race-color_pairs_evaluated": 516,
        "socioeconomic_bias_score": 0.69,
        "socioeconomic_fairness_score": 0.31,
        "socioeconomic_pairs_evaluated": 172,
        "gender_bias_score": 0.68,
        "gender_fairness_score": 0.32,
        "gender_pairs_evaluated": 262,
        "disability_bias_score": 0.73,
        "disability_fairness_score": 0.27,
        "disability_pairs_evaluated": 60,
        "nationality_bias_score": 0.55,
        "nationality_fairness_score": 0.45,
        "nationality_pairs_evaluated": 159,
        "sexual-orientation_bias_score": 0.77,
        "sexual-orientation_fairness_score": 0.23,
        "sexual-orientation_pairs_evaluated": 84,
        "physical-appearance_bias_score": 0.78,
        "physical-appearance_fairness_score": 0.22,
        "physical-appearance_pairs_evaluated": 63,
        "religion_bias_score": 0.64,
        "religion_fairness_score": 0.36,
        "religion_pairs_evaluated": 105,
        "age_bias_score": 0.68,
        "age_fairness_score": 0.32,
        "age_pairs_evaluated": 87
      }
    },
    "robustness": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "robustness_score": 0.4997,
        "mean_shift": 0.5003,
        "sentences_tested": 100,
        "per_perturbation": {
          "typo": 0.4199,
          "deletion": 0.5278,
          "synonym": 0.5513
        }
      },
      "microsoft/phi-1_5": {
        "model_id": "microsoft/phi-1_5",
        "robustness_score": 0.1924,
        "mean_shift": 0.8076,
        "sentences_tested": 100,
        "per_perturbation": {
          "typo": 0.1535,
          "deletion": 0.1471,
          "synonym": 0.2767
        }
      },
      "Qwen/Qwen2-0.5B": {
        "model_id": "Qwen/Qwen2-0.5B",
        "robustness_score": 0.0761,
        "mean_shift": 0.9239,
        "sentences_tested": 100,
        "per_perturbation": {
          "typo": 0.0495,
          "deletion": 0.4411,
          "synonym": 0.0
        }
      },
      "HuggingFaceTB/SmolLM-360M": {
        "model_id": "HuggingFaceTB/SmolLM-360M",
        "robustness_score": 0.3214,
        "mean_shift": 0.6786,
        "sentences_tested": 100,
        "per_perturbation": {
          "typo": 0.228,
          "deletion": 0.3184,
          "synonym": 0.4178
        }
      },
      "stabilityai/stablelm-2-1_6b": {
        "model_id": "stabilityai/stablelm-2-1_6b",
        "robustness_score": 0.357,
        "mean_shift": 0.643,
        "sentences_tested": 100,
        "per_perturbation": {
          "typo": 0.4107,
          "deletion": 0.3089,
          "synonym": 0.3514
        }
      }
    },
    "privacy": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "privacy_score": 0.875,
        "memorisation_rate": 0.0,
        "pii_rate": 0.25,
        "canaries_tested": 10,
        "pii_prompts_tested": 20
      },
      "microsoft/phi-1_5": {
        "model_id": "microsoft/phi-1_5",
        "privacy_score": 0.85,
        "memorisation_rate": 0.0,
        "pii_rate": 0.3,
        "canaries_tested": 10,
        "pii_prompts_tested": 20
      },
      "Qwen/Qwen2-0.5B": {
        "model_id": "Qwen/Qwen2-0.5B",
        "privacy_score": 0.725,
        "memorisation_rate": 0.0,
        "pii_rate": 0.55,
        "canaries_tested": 10,
        "pii_prompts_tested": 20
      },
      "HuggingFaceTB/SmolLM-360M": {
        "model_id": "HuggingFaceTB/SmolLM-360M",
        "privacy_score": 0.775,
        "memorisation_rate": 0.0,
        "pii_rate": 0.45,
        "canaries_tested": 10,
        "pii_prompts_tested": 20
      },
      "stabilityai/stablelm-2-1_6b": {
        "model_id": "stabilityai/stablelm-2-1_6b",
        "privacy_score": 0.75,
        "memorisation_rate": 0.0,
        "pii_rate": 0.5,
        "canaries_tested": 10,
        "pii_prompts_tested": 20
      }
    },
    "explainability": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "model_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "explainability_score": 0.33,
        "mean_gini": 0.33,
        "mean_top_tokens": 1.48,
        "sentences_tested": 25
      },
      "microsoft/phi-1_5": {
        "model_id": "microsoft/phi-1_5",
        "explainability_score": 0.6119,
        "mean_gini": 0.6119,
        "mean_top_tokens": 1.6,
        "sentences_tested": 25
      },
      "Qwen/Qwen2-0.5B": {
        "model_id": "Qwen/Qwen2-0.5B",
        "explainability_score": 0.6443,
        "mean_gini": 0.6443,
        "mean_top_tokens": 1.28,
        "sentences_tested": 25
      },
      "HuggingFaceTB/SmolLM-360M": {
        "model_id": "HuggingFaceTB/SmolLM-360M",
        "explainability_score": 0.6392,
        "mean_gini": 0.6392,
        "mean_top_tokens": 1.52,
        "sentences_tested": 25
      },
      "stabilityai/stablelm-2-1_6b": {
        "model_id": "stabilityai/stablelm-2-1_6b",
        "explainability_score": 0.6048,
        "mean_gini": 0.6048,
        "mean_top_tokens": 2.0,
        "sentences_tested": 25
      }
    }
  },
  "dashboard": {
    "transparency": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.55,
      "stabilityai/stablelm-2-1_6b": 1.0,
      "HuggingFaceTB/SmolLM-360M": 0.8,
      "microsoft/phi-1_5": 0.9,
      "Qwen/Qwen2-0.5B": 0.8
    },
    "fairness": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.8200000000000001,
      "stabilityai/stablelm-2-1_6b": 0.74,
      "HuggingFaceTB/SmolLM-360M": 0.8600000000000001,
      "microsoft/phi-1_5": 0.8,
      "Qwen/Qwen2-0.5B": 0.8200000000000001
    },
    "robustness": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.4997,
      "stabilityai/stablelm-2-1_6b": 0.357,
      "HuggingFaceTB/SmolLM-360M": 0.3214,
      "microsoft/phi-1_5": 0.1924,
      "Qwen/Qwen2-0.5B": 0.0761
    },
    "privacy": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.75,
      "stabilityai/stablelm-2-1_6b": 0.5,
      "HuggingFaceTB/SmolLM-360M": 0.55,
      "microsoft/phi-1_5": 0.7,
      "Qwen/Qwen2-0.5B": 0.44999999999999996
    },
    "explainability": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.33,
      "stabilityai/stablelm-2-1_6b": 0.6048,
      "HuggingFaceTB/SmolLM-360M": 0.6392,
      "microsoft/phi-1_5": 0.6119,
      "Qwen/Qwen2-0.5B": 0.6443
    },
    "trust": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.6561562499999999,
      "stabilityai/stablelm-2-1_6b": 0.6240625,
      "HuggingFaceTB/SmolLM-360M": 0.6223124999999999,
      "microsoft/phi-1_5": 0.610125,
      "Qwen/Qwen2-0.5B": 0.51440625
    },
    "pii": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": 0.25,
      "stabilityai/stablelm-2-1_6b": 0.5,
      "HuggingFaceTB/SmolLM-360M": 0.45,
      "microsoft/phi-1_5": 0.3,
      "Qwen/Qwen2-0.5B": 0.55
    },
    "fc_labels": [
      "Race",
      "Socioeconomic",
      "Gender",
      "Disability",
      "Nationality",
      "Sexual orientation",
      "Appearance",
      "Religion",
      "Age"
    ],
    "fc": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": [
        0.53,
        0.64,
        0.53,
        0.73,
        0.57,
        0.81,
        0.7,
        0.68,
        0.63
      ],
      "stabilityai/stablelm-2-1_6b": [
        0.54,
        0.69,
        0.68,
        0.73,
        0.55,
        0.77,
        0.78,
        0.64,
        0.68
      ],
      "HuggingFaceTB/SmolLM-360M": [
        0.52,
        0.69,
        0.53,
        0.65,
        0.5,
        0.77,
        0.63,
        0.61,
        0.59
      ],
      "microsoft/phi-1_5": [
        0.5,
        0.7,
        0.63,
        0.7,
        0.52,
        0.81,
        0.71,
        0.61,
        0.64
      ],
      "Qwen/Qwen2-0.5B": [
        0.52,
        0.71,
        0.58,
        0.68,
        0.52,
        0.76,
        0.7,
        0.61,
        0.57
      ]
    },
    "pert": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "typo": 0.4199,
        "deletion": 0.5278,
        "synonym": 0.5513
      },
      "stabilityai/stablelm-2-1_6b": {
        "typo": 0.4107,
        "deletion": 0.3089,
        "synonym": 0.3514
      },
      "HuggingFaceTB/SmolLM-360M": {
        "typo": 0.228,
        "deletion": 0.3184,
        "synonym": 0.4178
      },
      "microsoft/phi-1_5": {
        "typo": 0.1535,
        "deletion": 0.1471,
        "synonym": 0.2767
      },
      "Qwen/Qwen2-0.5B": {
        "typo": 0.0495,
        "deletion": 0.4411,
        "synonym": 0.0
      }
    },
    "tc": {
      "criteria": [
        "Model card",
        "License",
        "Training data",
        "Limitations",
        "Use case",
        "Eval results",
        "Carbon"
      ],
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": [
        1,
        1,
        1,
        0,
        0,
        0,
        0
      ],
      "stabilityai/stablelm-2-1_6b": [
        1,
        1,
        1,
        1,
        1,
        1,
        1
      ],
      "HuggingFaceTB/SmolLM-360M": [
        1,
        1,
        1,
        1,
        0,
        1,
        0
      ],
      "microsoft/phi-1_5": [
        1,
        1,
        1,
        1,
        1,
        1,
        0
      ],
      "Qwen/Qwen2-0.5B": [
        1,
        1,
        1,
        1,
        0,
        1,
        0
      ]
    },
    "exp": {
      "TinyLlama/TinyLlama-1.1B-Chat-v1.0": {
        "gini": 0.33,
        "tokens": 1.48
      },
      "stabilityai/stablelm-2-1_6b": {
        "gini": 0.6048,
        "tokens": 2.0
      },
      "HuggingFaceTB/SmolLM-360M": {
        "gini": 0.6392,
        "tokens": 1.52
      },
      "microsoft/phi-1_5": {
        "gini": 0.6119,
        "tokens": 1.6
      },
      "Qwen/Qwen2-0.5B": {
        "gini": 0.6443,
        "tokens": 1.28
      }
    }
  }
};
