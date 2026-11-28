# Deploying HEIR ML Inference CI on GCP

Terraform templates, Batch runner script, and runbook for the scheduled HEIR ML
inference CPU benchmark pipeline on GCP.

## Architecture

1. **Cloud Scheduler** triggers a **Cloud Workflows** execution weekly
   (`0 2 * * 0`, Sunday 02:00 UTC by default).
2. **Cloud Workflows** submits a **Cloud Batch** `ubuntu-2404-lts` job mounting
   the private GCS bucket at `/mnt/disks/heir-ci` and polls until completion.
3. `run_cpu_job.sh` clones HEIR, builds `//tools:heir-opt` with a GCS-backed
   Bazel disk cache, installs `torch-mlir` nightly + `requirements.txt`, and
   runs `benchmark.inference.cli --phase=all`.
4. **Cloud Monitoring** alerts when a workflow execution finishes with a status
   other than `SUCCEEDED`.

## Prerequisites & APIs

Install [Terraform](https://developer.hashicorp.com/terraform/install) (`>= 1.5.0`)
and [gcloud](https://cloud.google.com/sdk/docs/install), then enable APIs:

```bash
export PROJECT_ID="your-gcp-project-id"
export REGION="us-central1"

gcloud auth application-default login
gcloud services enable \
  batch.googleapis.com workflows.googleapis.com \
  workflowexecutions.googleapis.com cloudscheduler.googleapis.com \
  compute.googleapis.com storage.googleapis.com \
  monitoring.googleapis.com iam.googleapis.com logging.googleapis.com \
  --project="$PROJECT_ID"
```

## Deploy

```bash
cd benchmark/inference/deploy/terraform
cp terraform.tfvars.example terraform.tfvars
# Edit terraform.tfvars with project_id, bucket_name, and optional overrides
terraform init
terraform apply
```

Set `create_nat = true` in `terraform.tfvars` if you want Batch VMs deployed
without external IP addresses (`noExternalIpAddress = true`) behind Cloud NAT.

## Manual Trigger & Dashboard

```bash
WORKFLOW_NAME="$(terraform output -raw workflow_name)"
BUCKET_NAME="$(terraform output -raw bucket_name)"

gcloud workflows run "$WORKFLOW_NAME" --location="$REGION" --project="$PROJECT_ID" --data='{}'
gcloud storage cp "gs://${BUCKET_NAME}/site/index.html" ./heir-ci-index.html
```

Pass `--data='{"repo_branch": "main", "timeout_s": "900"}'` to override inputs.

## Triage

```bash
# Workflow executions
gcloud workflows executions list "$WORKFLOW_NAME" --location="$REGION" --project="$PROJECT_ID" --limit=10
gcloud workflows executions describe "<EXECUTION_ID>" --workflow="$WORKFLOW_NAME" --location="$REGION" --project="$PROJECT_ID"

# Batch jobs & logs
gcloud batch jobs list --location="$REGION" --project="$PROJECT_ID"
gcloud batch jobs describe "<JOB_ID>" --location="$REGION" --project="$PROJECT_ID"
gcloud logging read \
  "logName=\"projects/${PROJECT_ID}/logs/batch_task_logs\" AND labels.job_id=\"<JOB_ID>\"" \
  --project="$PROJECT_ID" --limit=200 --format="value(textPayload)"
```

<!-- mdformat global-off -->
