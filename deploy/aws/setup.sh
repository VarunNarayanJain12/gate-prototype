#!/usr/bin/env bash
# Creates the AWS pieces for the Gate demo. Run it in AWS CloudShell (console top bar -> CloudShell)
# while signed in as an admin with MFA. READ IT FIRST: every command is plain `aws ...`.
#
#   1. In CloudShell, upload the 4 files of deploy/aws/ (Actions -> Upload file), or paste them.
#   2. Optional: export BUDGET_EMAIL=you@example.com   (a bill alert goes there; not stored in git)
#   3. bash setup.sh
#
# Safe to run again: each step skips what already exists. Nothing here opens SSH; only 80/443 are open.
# Creates (all tagged Project=gate): 2 private S3 buckets, an instance role, a deployer IAM user
# (limited: can only run commands on the gate server and upload models), a security group, one EC2
# server, one Elastic IP. Prints the IP at the end: that is the DNS record to add.
set -euo pipefail
export AWS_PAGER=""
REGION=ap-southeast-1
INSTANCE_TYPE="${INSTANCE_TYPE:-t4g.small}"       # change to t4g.medium if the memory test says so
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
MODELS="gate-models-$ACCOUNT"; BACKUPS="gate-backups-$ACCOUNT"
TAG="Key=Project,Value=gate"
echo "Account $ACCOUNT, region $REGION, server type $INSTANCE_TYPE"
here=$(cd "$(dirname "$0")" && pwd)
render() { sed "s/__ACCOUNT__/$ACCOUNT/g" "$1"; }

echo "== S3 buckets (private, encrypted by default)"
for B in "$MODELS" "$BACKUPS"; do
  if ! aws s3api head-bucket --bucket "$B" 2>/dev/null; then
    aws s3api create-bucket --bucket "$B" --region "$REGION" \
      --create-bucket-configuration LocationConstraint="$REGION" >/dev/null
  fi
  aws s3api put-public-access-block --bucket "$B" --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  aws s3api put-bucket-tagging --bucket "$B" --tagging 'TagSet=[{Key=Project,Value=gate}]'
done
aws s3api put-bucket-lifecycle-configuration --bucket "$BACKUPS" --lifecycle-configuration \
  '{"Rules":[{"ID":"expire-30-days","Status":"Enabled","Filter":{"Prefix":"daily/"},"Expiration":{"Days":30}}]}'

echo "== server role (what the server itself may do)"
aws iam get-role --role-name gate-server >/dev/null 2>&1 || \
  aws iam create-role --role-name gate-server --assume-role-policy-document "file://$here/ec2-trust.json" \
    --tags "$TAG" >/dev/null
aws iam attach-role-policy --role-name gate-server --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
aws iam put-role-policy --role-name gate-server --policy-name gate-server-access \
  --policy-document "$(render "$here/gate-server-policy.json")"
aws iam get-instance-profile --instance-profile-name gate-server >/dev/null 2>&1 || {
  aws iam create-instance-profile --instance-profile-name gate-server >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name gate-server --role-name gate-server
  sleep 10   # IAM needs a moment before EC2 can use a new profile
}

echo "== deployer user (the login this PC uses to deploy; limited to the gate server)"
aws iam get-user --user-name gate-deployer >/dev/null 2>&1 || \
  aws iam create-user --user-name gate-deployer --tags "$TAG" >/dev/null
aws iam put-user-policy --user-name gate-deployer --policy-name gate-deployer-access \
  --policy-document "$(render "$here/gate-deployer-policy.json")"

echo "== network: security group with only web ports open"
VPC=$(aws ec2 describe-vpcs --region "$REGION" --filters Name=isDefault,Values=true --query 'Vpcs[0].VpcId' --output text)
[ "$VPC" != "None" ] || { echo "No default VPC in $REGION; tell Claude." >&2; exit 1; }
SG=$(aws ec2 describe-security-groups --region "$REGION" --filters Name=group-name,Values=gate-web Name=vpc-id,Values="$VPC" \
     --query 'SecurityGroups[0].GroupId' --output text)
if [ "$SG" = "None" ]; then
  SG=$(aws ec2 create-security-group --region "$REGION" --group-name gate-web --vpc-id "$VPC" \
       --description "Gate demo: web only, no SSH" --tag-specifications "ResourceType=security-group,Tags=[{$TAG}]" \
       --query GroupId --output text)
  for PORT in 80 443; do
    aws ec2 authorize-security-group-ingress --region "$REGION" --group-id "$SG" --protocol tcp --port "$PORT" --cidr 0.0.0.0/0 >/dev/null
  done
fi

echo "== server"
ID=$(aws ec2 describe-instances --region "$REGION" --filters Name=tag:Project,Values=gate \
     Name=instance-state-name,Values=pending,running,stopped --query 'Reservations[0].Instances[0].InstanceId' --output text)
if [ "$ID" = "None" ]; then
  ARCH=arm64; case "$INSTANCE_TYPE" in t3*|t2*|m5*|c5*) ARCH=amd64 ;; esac
  AMI=$(aws ssm get-parameter --region "$REGION" --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/$ARCH/hvm/ebs-gp3/ami-id" \
        --query Parameter.Value --output text)
  ID=$(aws ec2 run-instances --region "$REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
       --iam-instance-profile Name=gate-server --security-group-ids "$SG" \
       --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=30,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' \
       --metadata-options HttpTokens=required,HttpEndpoint=enabled \
       --tag-specifications "ResourceType=instance,Tags=[{$TAG},{Key=Name,Value=gate-server}]" "ResourceType=volume,Tags=[{$TAG}]" \
       --query 'Instances[0].InstanceId' --output text)
fi
aws ec2 wait instance-running --region "$REGION" --instance-ids "$ID"

echo "== fixed public address (Elastic IP)"
EIP=$(aws ec2 describe-addresses --region "$REGION" --filters Name=tag:Project,Values=gate --query 'Addresses[0].AllocationId' --output text)
if [ "$EIP" = "None" ]; then
  EIP=$(aws ec2 allocate-address --region "$REGION" --domain vpc --tag-specifications "ResourceType=elastic-ip,Tags=[{$TAG}]" \
        --query AllocationId --output text)
fi
aws ec2 associate-address --region "$REGION" --instance-id "$ID" --allocation-id "$EIP" >/dev/null
IP=$(aws ec2 describe-addresses --region "$REGION" --allocation-ids "$EIP" --query 'Addresses[0].PublicIp' --output text)

if [ -n "${BUDGET_EMAIL:-}" ]; then
  echo "== monthly budget alert (80% of 60 USD, whole account)"
  aws budgets create-budget --account-id "$ACCOUNT" --budget '{"BudgetName":"gate-monthly","BudgetLimit":{"Amount":"60","Unit":"USD"},"TimeUnit":"MONTHLY","BudgetType":"COST"}' \
    --notifications-with-subscribers "[{\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":80,\"ThresholdType\":\"PERCENTAGE\"},\"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]}]" 2>&1 | head -3 || true
fi

cat <<DONE

==== DONE ====
Server:         $ID  ($INSTANCE_TYPE)
Public IP:      $IP
Models bucket:  $MODELS
Backup bucket:  $BACKUPS

Next:
 1. DNS: at your domain provider add an A record   gatedemo  ->  $IP
 2. Create an access key for the IAM user gate-deployer (IAM console -> Users -> gate-deployer ->
    Security credentials -> Create access key -> "Command Line Interface"). On your PC run
    "aws configure --profile gate-deployer" and paste it there. Never paste the key into chat.
DONE
