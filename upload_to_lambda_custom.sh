#!/bin/bash
# Custom Upload Script for Lambda Labs with specific SSH key
# Uploads all necessary files to Lambda Labs instance

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 LAMBDA LABS UPLOAD SCRIPT (Custom Key)${NC}"
echo "================================="

# SSH Key path
SSH_KEY="/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/clustering_results_phase1/trinsrv2_key"

# Check if IP is provided
if [ $# -eq 0 ]; then
    echo -e "${RED}❌ Error: Please provide Lambda Labs instance IP${NC}"
    echo "Usage: $0 <LAMBDA_LABS_IP> [NPZ_FILE]"
    echo "Example: $0 209.20.159.47 ../output/clustering_results_phase1/ALL_COMBINED_features.npz"
    exit 1
fi

LAMBDA_IP=$1
NPZ_FILE=$2

echo -e "${BLUE}📋 Target instance:${NC} $LAMBDA_IP"
echo -e "${BLUE}📋 SSH Key:${NC} $SSH_KEY"

# Test connection
echo -e "${YELLOW}🔍 Testing SSH connection...${NC}"
if ssh -i "$SSH_KEY" -o ConnectTimeout=10 -o BatchMode=yes ubuntu@$LAMBDA_IP exit &>/dev/null; then
    echo -e "${GREEN}   ✅ SSH connection successful${NC}"
else
    echo -e "${RED}   ❌ SSH connection failed${NC}"
    echo "   Please check:"
    echo "   - Instance IP is correct"
    echo "   - SSH key is properly configured"
    echo "   - Instance is running"
    exit 1
fi

# List of required files to upload
REQUIRED_FILES=(
    "lambda_labs_clustering.py"
    "lambda_setup.sh"
    "quick_test.py"
    "requirements_lambda.txt"
    "GUIDE_LAMBDA_LABS.md"
    "upload_to_lambda.sh"
)

echo -e "${YELLOW}📤 Uploading code files...${NC}"

# Upload each required file
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo -e "${BLUE}   📄 Uploading $file...${NC}"
        if scp -i "$SSH_KEY" "$file" ubuntu@$LAMBDA_IP:~/; then
            echo -e "${GREEN}   ✅ $file uploaded${NC}"
        else
            echo -e "${RED}   ❌ Failed to upload $file${NC}"
            exit 1
        fi
    else
        echo -e "${YELLOW}   ⚠️  $file not found (skipping)${NC}"
    fi
done

# Upload .npz file if provided
if [ -n "$NPZ_FILE" ]; then
    if [ -f "$NPZ_FILE" ]; then
        echo -e "${YELLOW}📤 Uploading .npz file: $NPZ_FILE${NC}"
        echo -e "${BLUE}   📊 File size: $(ls -lh "$NPZ_FILE" | awk '{print $5}')${NC}"
        echo -e "${BLUE}   ⏱️  This may take a while for large files...${NC}"
        
        # Use rsync for large files with progress
        if rsync -avz --progress -e "ssh -i $SSH_KEY" "$NPZ_FILE" ubuntu@$LAMBDA_IP:~/; then
            echo -e "${GREEN}   ✅ $NPZ_FILE uploaded successfully${NC}"
        else
            echo -e "${RED}   ❌ Failed to upload $NPZ_FILE${NC}"
            exit 1
        fi
    else
        echo -e "${RED}   ❌ .npz file not found: $NPZ_FILE${NC}"
        exit 1
    fi
else
    echo -e "${YELLOW}   ℹ️  No .npz file specified${NC}"
    echo -e "${BLUE}   💡 Upload later with: scp -i $SSH_KEY your_file.npz ubuntu@$LAMBDA_IP:~/${NC}"
fi

# Make scripts executable
echo -e "${YELLOW}🔧 Setting up permissions...${NC}"
ssh -i "$SSH_KEY" ubuntu@$LAMBDA_IP "chmod +x *.sh *.py"
echo -e "${GREEN}   ✅ Permissions set${NC}"

# List uploaded files
echo -e "${YELLOW}📋 Verifying uploaded files...${NC}"
ssh -i "$SSH_KEY" ubuntu@$LAMBDA_IP "ls -lh" | while read line; do
    echo -e "${BLUE}   $line${NC}"
done

echo ""
echo -e "${GREEN}✅ UPLOAD COMPLETED SUCCESSFULLY!${NC}"
echo "================================="
echo -e "${BLUE}📋 Next steps:${NC}"
echo "1. Connect to instance:"
echo -e "   ${YELLOW}ssh -i $SSH_KEY ubuntu@$LAMBDA_IP${NC}"
echo ""
echo "2. Run setup (one time only):"
echo -e "   ${YELLOW}./lambda_setup.sh${NC}"
echo ""
if [ -n "$NPZ_FILE" ]; then
    echo "3. Test your setup:"
    echo -e "   ${YELLOW}python quick_test.py --npz-file $(basename "$NPZ_FILE")${NC}"
    echo ""
    echo "4. Run clustering:"
    echo -e "   ${YELLOW}source activate_gpu_env.sh${NC}"
    echo -e "   ${YELLOW}python lambda_labs_clustering.py --npz-file $(basename "$NPZ_FILE")${NC}"
else
    echo "3. Upload your .npz file:"
    echo -e "   ${YELLOW}scp -i $SSH_KEY your_file.npz ubuntu@$LAMBDA_IP:~/${NC}"
    echo ""
    echo "4. Test setup:"
    echo -e "   ${YELLOW}python quick_test.py --npz-file your_file.npz${NC}"
    echo ""
    echo "5. Run clustering:"
    echo -e "   ${YELLOW}source activate_gpu_env.sh${NC}"
    echo -e "   ${YELLOW}python lambda_labs_clustering.py --npz-file your_file.npz${NC}"
fi

echo ""
echo -e "${BLUE}💡 Pro tips:${NC}"
echo -e "   • Use ${YELLOW}screen${NC} or ${YELLOW}tmux${NC} for long-running processes"
echo -e "   • Monitor with ${YELLOW}nvidia-smi${NC} to check GPU usage"
echo -e "   • Don't forget to terminate the instance when done!"
echo "=================================" 