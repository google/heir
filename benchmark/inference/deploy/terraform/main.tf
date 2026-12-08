terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 5.0, < 7.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  name_prefix          = "heir-ml-ci"
  image_uri            = "projects/ubuntu-os-cloud/global/images/family/ubuntu-2404-lts"
  boot_disk_size_gb    = 200
  job_max_run_duration = "14400s"
  repo_url             = "https://github.com/google/heir.git"
  repo_branch          = "main"
  network_uri          = can(regex("^(projects/|global/|https://)", var.network)) ? var.network : "global/networks/${var.network}"
  subnetwork_uri       = var.subnetwork == "" ? "" : (can(regex("^(projects/|regions/|https://)", var.subnetwork)) ? var.subnetwork : "regions/${var.region}/subnetworks/${var.subnetwork}")
}

resource "google_storage_bucket" "ci_store" {
  name                        = var.bucket_name
  project                     = var.project_id
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false

  lifecycle_rule {
    condition {
      age            = 90
      matches_prefix = ["runs/"]
    }
    action { type = "Delete" }
  }
  lifecycle_rule {
    condition {
      age            = 30
      matches_prefix = ["bazel-cache/"]
    }
    action { type = "Delete" }
  }
}

resource "google_storage_bucket_object" "run_cpu_job" {
  name   = "scripts/run_cpu_job.sh"
  bucket = google_storage_bucket.ci_store.name
  source = "${path.module}/../run_cpu_job.sh"
}

resource "google_service_account" "runner" {
  account_id = "${local.name_prefix}-runner"
  project    = var.project_id
}
resource "google_storage_bucket_iam_member" "runner_bucket_viewer" {
  bucket = google_storage_bucket.ci_store.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.runner.email}"
}
resource "google_storage_bucket_iam_member" "runner_bucket" {
  bucket = google_storage_bucket.ci_store.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.runner.email}"
  condition {
    title       = "Exclude scripts prefix from runner write access"
    description = "Prevent the runner service account from modifying or deleting bootstrap scripts."
    expression  = "!resource.name.startsWith(\"projects/_/buckets/${google_storage_bucket.ci_store.name}/objects/scripts/\")"
  }
}
resource "google_project_iam_member" "runner_roles" {
  for_each = toset(["roles/logging.logWriter", "roles/batch.agentReporter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.runner.email}"
}

resource "google_service_account" "orchestrator" {
  account_id = "${local.name_prefix}-orchestrator"
  project    = var.project_id
}
resource "google_project_iam_member" "orchestrator_roles" {
  for_each = toset(["roles/batch.jobsEditor", "roles/workflows.invoker"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.orchestrator.email}"
}
resource "google_service_account_iam_member" "orchestrator_act_as_runner" {
  service_account_id = google_service_account.runner.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.orchestrator.email}"
}

resource "google_compute_router" "nat_router" {
  count   = var.create_nat ? 1 : 0
  name    = "${local.name_prefix}-router"
  project = var.project_id
  region  = var.region
  network = var.network
}
resource "google_compute_router_nat" "nat" {
  count                              = var.create_nat ? 1 : 0
  name                               = "${local.name_prefix}-nat"
  project                            = var.project_id
  region                             = var.region
  router                             = google_compute_router.nat_router[0].name
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"
}

resource "google_workflows_workflow" "cpu_benchmark" {
  name            = "${local.name_prefix}-cpu"
  project         = var.project_id
  region          = var.region
  service_account = "projects/${var.project_id}/serviceAccounts/${google_service_account.orchestrator.unique_id}"
  source_contents = templatefile("${path.module}/workflow.yaml.tftpl", {
    name_prefix          = local.name_prefix
    image_uri            = local.image_uri
    boot_disk_size_gb    = local.boot_disk_size_gb
    job_max_run_duration = local.job_max_run_duration
    repo_url             = local.repo_url
    repo_branch          = local.repo_branch
    network_uri          = local.network_uri
    subnetwork_uri       = local.subnetwork_uri
    project_id           = var.project_id
    region               = var.region
    bucket_name          = google_storage_bucket.ci_store.name
    runner_sa_email      = google_service_account.runner.email
    machine_type         = var.machine_type
    create_nat           = var.create_nat
  })
  depends_on = [google_storage_bucket_object.run_cpu_job, google_project_iam_member.orchestrator_roles, google_service_account_iam_member.orchestrator_act_as_runner]
}

resource "google_cloud_scheduler_job" "weekly_cpu_benchmark" {
  name       = "${local.name_prefix}-weekly-cpu"
  project    = var.project_id
  region     = var.region
  schedule   = var.schedule
  time_zone  = "Etc/UTC"
  depends_on = [google_project_iam_member.orchestrator_roles]

  http_target {
    http_method = "POST"
    uri         = "https://workflowexecutions.googleapis.com/v1/${google_workflows_workflow.cpu_benchmark.id}/executions"
    body        = base64encode(jsonencode({}))
    headers     = { "Content-Type" = "application/json" }
    oauth_token { service_account_email = google_service_account.orchestrator.email }
  }
}

resource "google_monitoring_alert_policy" "workflow_failure" {
  display_name          = "${local.name_prefix} CPU benchmark workflow failed"
  project               = var.project_id
  combiner              = "OR"
  notification_channels = var.notification_channels

  conditions {
    display_name = "Workflow finished with non-SUCCEEDED status"
    condition_threshold {
      filter          = "metric.type = \"workflows.googleapis.com/finished_execution_count\" AND resource.type = \"workflows.googleapis.com/Workflow\" AND resource.labels.workflow_id = \"${google_workflows_workflow.cpu_benchmark.name}\" AND metric.labels.status != \"SUCCEEDED\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"
      aggregations {
        alignment_period     = "60s"
        per_series_aligner   = "ALIGN_DELTA"
        cross_series_reducer = "REDUCE_SUM"
        group_by_fields      = ["resource.label.workflow_id"]
      }
    }
  }
}
