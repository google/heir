variable "project_id" {
  type        = string
  description = "GCP project ID for HEIR ML inference CI."
}

variable "bucket_name" {
  type        = string
  description = "Globally unique GCS bucket name for results and caches."
}

variable "region" {
  type        = string
  default     = "us-central1"
  description = "GCP region for all CI resources."
}

variable "schedule" {
  type        = string
  default     = "0 2 * * 0"
  description = "Cron schedule for Cloud Scheduler (UTC)."
}

variable "machine_type" {
  type        = string
  default     = "n2-standard-16"
  description = "Compute Engine machine type for Cloud Batch VMs."
}

variable "create_nat" {
  type        = bool
  default     = false
  description = "Create Cloud Router/NAT and disable VM external IPs."
}

variable "notification_channels" {
  type        = list(string)
  default     = []
  description = "Cloud Monitoring notification channel resource names."
}

variable "network" {
  type        = string
  default     = "default"
  description = "VPC network name or URI for Batch VMs and optional NAT."
}

variable "subnetwork" {
  type        = string
  default     = ""
  description = "Optional subnetwork name or URI override."
}
