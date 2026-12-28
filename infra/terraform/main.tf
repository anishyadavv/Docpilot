# DocPilot Reference AWS Infrastructure (Terraform)
# Portfolio & AWS interview reference; local dev runs without AWS credentials.

terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

variable "aws_region" {
  type    = string
  default = "ap-south-1"
}

variable "environment" {
  type    = string
  default = "dev"
}

# 1. Versioned document bucket
resource "aws_s3_bucket" "documents" {
  bucket = "docpilot-documents-${var.environment}"
}

resource "aws_s3_bucket_versioning" "documents" {
  bucket = aws_s3_bucket.documents.id
  versioning_configuration {
    status = "Enabled"
  }
}

# 2. Event-driven ingestion queue + Dead-Letter Queue
resource "aws_sqs_queue" "ingest_dlq" {
  name                      = "docpilot-ingest-dlq-${var.environment}"
  message_retention_seconds = 1209600
}

resource "aws_sqs_queue" "ingest_queue" {
  name                       = "docpilot-ingest-${var.environment}"
  visibility_timeout_seconds = 180 # 6x p99 Lambda duration
  redrive_policy = jsonencode({
    deadLetterTargetArn = aws_sqs_queue.ingest_dlq.arn
    maxReceiveCount     = 3
  })
}

# 3. Conversation memory & session state with TTL
resource "aws_dynamodb_table" "sessions" {
  name         = "docpilot-sessions-${var.environment}"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "tenant_id"
  range_key    = "session_id"

  attribute {
    name = "tenant_id"
    type = "S"
  }
  attribute {
    name = "session_id"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

# 4. Least-privilege IAM role (scoped Bedrock ARNs, no wildcards)
resource "aws_iam_role" "api_lambda_role" {
  name = "docpilot-api-role-${var.environment}"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "api_least_privilege" {
  name = "docpilot-api-least-privilege-${var.environment}"
  role = aws_iam_role.api_lambda_role.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid    = "ScopedBedrockModels"
        Effect = "Allow"
        Action = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
        Resource = [
          "arn:aws:bedrock:${var.aws_region}::foundation-model/anthropic.claude-3-5-haiku-20241022-v1:0",
          "arn:aws:bedrock:${var.aws_region}::foundation-model/anthropic.claude-3-5-sonnet-20241022-v2:0",
          "arn:aws:bedrock:${var.aws_region}::foundation-model/amazon.titan-embed-text-v2:0"
        ]
      },
      {
        Sid      = "ScopedDynamoSessionRW"
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:UpdateItem"]
        Resource = [aws_dynamodb_table.sessions.arn]
      }
    ]
  })
}
