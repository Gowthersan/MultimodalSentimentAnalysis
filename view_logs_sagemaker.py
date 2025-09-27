
import boto3


client = boto3.client("logs", region_name="eu-north-1")  # adapte la région

log_group = "/aws/sagemaker/TrainingJobs"
log_stream = "pytorch-training-2025-09-22-13-55-45-672/algo-1-1758549412"  # le nom exact du stream

# Récupère les derniers logs
response = client.get_log_events(
    logGroupName=log_group,
    logStreamName=log_stream,
    startFromHead=True
)

for event in response["events"]:
    print(event["message"])
