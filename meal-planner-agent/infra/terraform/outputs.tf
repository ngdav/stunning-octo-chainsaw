output "firestore_database_name" {
  description = "Provisioned Cloud Firestore database resource name."
  value       = google_firestore_database.default.name
}

output "model_armor_template_name" {
  description = "Provisioned Model Armor template resource name."
  value       = google_model_armor_template.meal_planner_guard.name
}
