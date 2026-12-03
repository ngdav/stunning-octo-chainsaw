# Least-privilege IAM roles required by the Agent Runtime Agent Identity principal
# (supplementing the default roles granted automatically by `agents-cli deploy`).
locals {
  agent_runtime_extra_roles = var.agent_identity_principal != "" ? toset([
    "roles/datastore.user",
    "roles/modelarmor.user",
    "roles/cloudtrace.agent",
    "roles/secretmanager.secretAccessor",
  ]) : toset([])
}

resource "google_project_iam_member" "agent_identity_roles" {
  for_each = local.agent_runtime_extra_roles
  project  = var.project_id
  role     = each.value
  member   = var.agent_identity_principal
}
