variable "project_id" {
  description = "Google Cloud Project ID hosting Meal Planner Agent resources."
  type        = string
}

variable "region" {
  description = "Google Cloud region for Firestore, Agent Runtime, and Model Armor."
  type        = string
  default     = "us-central1"
}

variable "model_armor_template_id" {
  description = "Template ID for the regional Model Armor security guardrail policy."
  type        = string
  default     = "meal-planner-guard"
}

variable "agent_identity_principal" {
  description = "Optional Agent Identity IAM principal (principal://...) created by agents-cli deploy --agent-identity."
  type        = string
  default     = ""
}
