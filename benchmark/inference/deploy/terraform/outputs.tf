output "bucket_name" {
  value = google_storage_bucket.ci_store.name
}

output "workflow_name" {
  value = google_workflows_workflow.cpu_benchmark.name
}

output "runner_service_account" {
  value = google_service_account.runner.email
}

output "alert_policy_name" {
  value = google_monitoring_alert_policy.workflow_failure.name
}
