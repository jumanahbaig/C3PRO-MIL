#!/bin/bash
# Custom Upload Script for Lambda Labs Multi-GPU Instance
# Optimized for server-to-server transfers (remote server → Lambda Labs)
# Uploads all necessary files and large .npz datasets

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}🚀 LAMBDA LABS MULTI-GPU UPLOAD SCRIPT${NC}"
echo "====================================="

# SSH Key paths (try multiple common locations)
SSH_KEY_PATHS=(
    "/u/trinhvq/Documents/maxencepelloux/HE/THESIS_PANK_DEV/output/clustering_results_phase1/trinsrv2_key"
    "~/.ssh/trinsrv2_key"
    "./trinsrv2_key"
    "~/trinsrv2_key"
)

# Find SSH key
SSH_KEY=""
for key_path in "${SSH_KEY_PATHS[@]}"; do
    if [ -f "$key_path" ]; then
        SSH_KEY="$key_path"
        break
    fi
done

if [ -z "$SSH_KEY" ]; then
    echo -e "${RED}❌ Error: SSH key not found in any of these locations:${NC}"
    for key_path in "${SSH_KEY_PATHS[@]}"; do
        echo "   $key_path"
    done
    echo ""
    echo -e "${YELLOW}💡 Please copy your SSH key to one of these locations or modify the script${NC}"
    exit 1
fi

echo -e "${BLUE}📋 Found SSH Key:${NC} $SSH_KEY"

# Check if IP is provided
if [ $# -eq 0 ]; then
    echo -e "${RED}❌ Error: Please provide Lambda Labs instance IP${NC}"
    echo ""
    echo -e "${YELLOW}Usage:${NC}"
    echo "  $0 <LAMBDA_LABS_IP> [NPZ_FILE]"
    echo ""
    echo -e "${YELLOW}Examples:${NC}"
    echo "  # Upload code only (from remote server):"
    echo "  $0 NEW_LAMBDA_IP"
    echo ""
    echo "  # Upload code + .npz file (server-to-server transfer):"
    echo "  $0 NEW_LAMBDA_IP /path/to/your/137GB_file.npz"
    echo ""
    exit 1
fi

LAMBDA_IP=$1
NPZ_FILE=$2

echo -e "${BLUE}📋 Target Lambda instance:${NC} $LAMBDA_IP"
echo -e "${BLUE}📋 Transfer mode:${NC} Server-to-server"

# Test connection with better error handling
echo -e "${YELLOW}🔍 Testing SSH connection to Lambda Labs...${NC}"
if ssh -i "$SSH_KEY" -o ConnectTimeout=15 -o BatchMode=yes -o StrictHostKeyChecking=no ubuntu@$LAMBDA_IP exit &>/dev/null; then
    echo -e "${GREEN}   ✅ SSH connection successful${NC}"
else
    echo -e "${RED}   ❌ SSH connection failed${NC}"
    echo ""
    echo -e "${YELLOW}🔧 Troubleshooting:${NC}"
    echo "   1. Verify instance IP: $LAMBDA_IP"
    echo "   2. Check if Lambda Labs instance is running"
    echo "   3. Verify SSH key permissions: chmod 600 $SSH_KEY"
    echo "   4. Test manual connection: ssh -i $SSH_KEY ubuntu@$LAMBDA_IP"
    exit 1
fi

# Check instance type and GPU count
echo -e "${YELLOW}🔍 Checking Lambda Labs instance configuration...${NC}"
GPU_INFO=$(ssh -i "$SSH_KEY" ubuntu@$LAMBDA_IP "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null || echo "Unknown")
if [ "$GPU_INFO" != "Unknown" ]; then
    GPU_COUNT=$(echo "$GPU_INFO" | wc -l)
    echo -e "${GREEN}   ✅ Found $GPU_COUNT GPU(s):${NC}"
    echo "$GPU_INFO" | while read line; do
        echo -e "${BLUE}      $line${NC}"
    done
    
    if [ "$GPU_COUNT" -ge 4 ]; then
        echo -e "${GREEN}   🚀 Multi-GPU configuration detected! Perfect for your 137GB dataset.${NC}"
    elif [ "$GPU_COUNT" -ge 2 ]; then
        echo -e "${YELLOW}   ⚠️  Dual-GPU detected. Will work but multi-GPU (4-8 GPUs) recommended for 137GB.${NC}"
    else
        echo -e "${RED}   ⚠️  Single GPU detected. Consider upgrading to multi-GPU instance for 137GB dataset.${NC}"
    fi
else
    echo -e "${YELLOW}   ⚠️  Could not detect GPU configuration${NC}"
fi

# List of required files to upload
REQUIRED_FILES=(
    "lambda_labs_clustering.py"
    "lambda_setup.sh" 
    "quick_test.py"
    "requirements_lambda.txt"
    "README_MULTI_GPU.md"
    "GUIDE_LAMBDA_LABS.md"
)

echo ""
echo -e "${YELLOW}📤 Uploading multi-GPU clustering code...${NC}"

# Upload each required file
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$file" ]; then
        echo -e "${BLUE}   📄 Uploading $file...${NC}"
        if scp -i "$SSH_KEY" -o StrictHostKeyChecking=no "$file" ubuntu@$LAMBDA_IP:~/; then
            echo -e "${GREEN}   ✅ $file uploaded${NC}"
        else
            echo -e "${RED}   ❌ Failed to upload $file${NC}"
            exit 1
        fi
    else
        echo -e "${YELLOW}   ⚠️  $file not found (skipping)${NC}"
    fi
done

# Enhanced .npz file upload for large datasets
if [ -n "$NPZ_FILE" ]; then
    if [ -f "$NPZ_FILE" ]; then
        echo ""
        echo -e "${YELLOW}📤 Server-to-server transfer of large dataset...${NC}"
        
        # Get file info
        FILE_SIZE=$(ls -lh "$NPZ_FILE" | awk '{print $5}')
        FILE_SIZE_BYTES=$(ls -l "$NPZ_FILE" | awk '{print $5}')
        
        echo -e "${BLUE}   📊 Dataset: $(basename "$NPZ_FILE")${NC}"
        echo -e "${BLUE}   📊 Size: $FILE_SIZE${NC}"
        
        # Estimate transfer time (assuming ~100 MB/s server-to-server)
        TRANSFER_TIME_SEC=$((FILE_SIZE_BYTES / 100000000))
        TRANSFER_TIME_MIN=$((TRANSFER_TIME_SEC / 60))
        echo -e "${BLUE}   ⏱️  Estimated transfer time: ~$TRANSFER_TIME_MIN minutes${NC}"
        
        echo -e "${BLUE}   🚀 Starting optimized server-to-server transfer...${NC}"
        echo -e "${YELLOW}   💡 This transfer runs directly between servers (much faster!)${NC}"
        
        # Use rsync with optimizations for large files
        if rsync -avz --progress --partial --inplace \
                 --compress-level=1 \
                 -e "ssh -i $SSH_KEY -o StrictHostKeyChecking=no -o Compression=no" \
                 "$NPZ_FILE" ubuntu@$LAMBDA_IP:~/; then
            echo -e "${GREEN}   ✅ Dataset uploaded successfully!${NC}"
            
            # Verify file integrity
            echo -e "${YELLOW}   🔍 Verifying file integrity...${NC}"
            LOCAL_SIZE=$(ls -l "$NPZ_FILE" | awk '{print $5}')
            REMOTE_SIZE=$(ssh -i "$SSH_KEY" ubuntu@$LAMBDA_IP "ls -l $(basename "$NPZ_FILE")" | awk '{print $5}')
            
            if [ "$LOCAL_SIZE" = "$REMOTE_SIZE" ]; then
                echo -e "${GREEN}   ✅ File integrity verified (${FILE_SIZE})${NC}"
            else
                echo -e "${RED}   ❌ File size mismatch! Please retry transfer.${NC}"
                exit 1
            fi
        else
            echo -e "${RED}   ❌ Failed to upload $NPZ_FILE${NC}"
            echo -e "${YELLOW}   💡 Try running the transfer command manually:${NC}"
            echo "   rsync -avz --progress --partial -e \"ssh -i $SSH_KEY\" \"$NPZ_FILE\" ubuntu@$LAMBDA_IP:~/"
            exit 1
        fi
    else
        echo -e "${RED}   ❌ .npz file not found: $NPZ_FILE${NC}"
        exit 1
    fi
else
    echo ""
    echo -e "${YELLOW}   ℹ️  No .npz file specified${NC}"
    echo -e "${BLUE}   💡 Transfer your 137GB file later with:${NC}"
    echo "   rsync -avz --progress --partial -e \"ssh -i $SSH_KEY\" /path/to/your_file.npz ubuntu@$LAMBDA_IP:~/"
fi

# Make scripts executable and run quick setup check
echo ""
echo -e "${YELLOW}🔧 Setting up permissions and initial configuration...${NC}"
ssh -i "$SSH_KEY" ubuntu@$LAMBDA_IP "chmod +x *.sh *.py" && echo -e "${GREEN}   ✅ Permissions set${NC}"

# List uploaded files with sizes
echo -e "${YELLOW}📋 Verifying uploaded files...${NC}"
ssh -i "$SSH_KEY" ubuntu@$LAMBDA_IP "ls -lh *.py *.sh *.md *.txt *.npz 2>/dev/null || ls -lh" | while read line; do
    echo -e "${BLUE}   $line${NC}"
done

echo ""
echo -e "${GREEN}✅ MULTI-GPU SETUP UPLOAD COMPLETED!${NC}"
echo "====================================="
echo -e "${BLUE}📋 What was uploaded:${NC}"
echo "   • Multi-GPU clustering script (Dask + cuML)"
echo "   • Enhanced setup script with RAPIDS + Dask-CUDA"
echo "   • Multi-GPU testing and validation tools"
echo "   • Comprehensive documentation"
if [ -n "$NPZ_FILE" ]; then
    echo "   • Your dataset: $(basename "$NPZ_FILE") ($FILE_SIZE)"
fi

echo ""
echo -e "${BLUE}📋 Next steps on Lambda Labs instance:${NC}"
echo ""
echo "1. Connect to your multi-GPU instance:"
echo -e "   ${YELLOW}ssh -i $SSH_KEY ubuntu@$LAMBDA_IP${NC}"
echo ""
echo "2. Run one-time setup (installs RAPIDS + Dask-CUDA):"
echo -e "   ${YELLOW}./lambda_setup.sh${NC}"
echo ""
if [ -n "$NPZ_FILE" ]; then
    echo "3. Test your multi-GPU setup:"
    echo -e "   ${YELLOW}python quick_test.py --npz-file $(basename "$NPZ_FILE")${NC}"
    echo ""
    echo "4. Run multi-GPU clustering (137GB dataset):"
    echo -e "   ${YELLOW}source activate_gpu_env.sh${NC}"
    echo -e "   ${YELLOW}python lambda_labs_clustering.py --npz-file $(basename "$NPZ_FILE") --multi-gpu --chunk-size-gb 25${NC}"
else
    echo "3. Upload your dataset (137GB .npz file):"
    echo -e "   ${YELLOW}rsync -avz --progress --partial -e \"ssh -i $SSH_KEY\" /path/to/your_file.npz ubuntu@$LAMBDA_IP:~/${NC}"
    echo ""
    echo "4. Test setup:"
    echo -e "   ${YELLOW}python quick_test.py --npz-file your_file.npz${NC}"
    echo ""
    echo "5. Run multi-GPU clustering:"
    echo -e "   ${YELLOW}source activate_gpu_env.sh${NC}"
    echo -e "   ${YELLOW}python lambda_labs_clustering.py --npz-file your_file.npz --multi-gpu --chunk-size-gb 25${NC}"
fi

echo ""
echo -e "${BLUE}💡 Multi-GPU Pro Tips:${NC}"
echo -e "   • Use ${YELLOW}screen${NC} or ${YELLOW}tmux${NC} for long-running clustering (2-3 hours)"
echo -e "   • Monitor with ${YELLOW}nvidia-smi -l 2${NC} to watch all GPUs in real-time"
echo -e "   • Expected performance: 137GB dataset in ~2-3 hours with 8x A100"
echo -e "   • Total cost estimate: ~$25-35 for complete analysis"
echo -e "   • Don't forget to terminate instance when done to save costs!"
echo ""
echo -e "${GREEN}🚀 Ready for production-scale multi-GPU clustering!${NC}"
echo "=====================================" 