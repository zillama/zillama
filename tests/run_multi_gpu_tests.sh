#!/usr/bin/env bash
#
# Multi-GPU Test Runner for Zillama Vulkan Backend
# Supports Intel Arc iGPU, NVIDIA RTX 3060, and multi-GPU configurations
#
# Usage:
#   ./run_multi_gpu_tests.sh [intel|nvidia|both|all]
#
# Examples:
#   ./run_multi_gpu_tests.sh intel   # Test on Intel Arc only
#   ./run_multi_gpu_tests.sh nvidia  # Test on NVIDIA RTX 3060 only
#   ./run_multi_gpu_tests.sh both    # Test on both GPUs simultaneously
#   ./run_multi_gpu_tests.sh all     # Run all test combinations

set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Test mode
MODE="${1:-all}"

echo -e "${BLUE}================================${NC}"
echo -e "${BLUE}Zillama Multi-GPU Test Suite${NC}"
echo -e "${BLUE}================================${NC}"
echo ""

# Build tests first
echo -e "${YELLOW}Building tests...${NC}"
zig build test 2>&1 | head -20
echo ""

# Function to run tests with specific device configuration
run_test() {
    local test_name="$1"
    local devices="$2"
    local description="$3"
    
    echo -e "${GREEN}=== ${description} ===${NC}"
    echo -e "GGML_VK_VISIBLE_DEVICES=${devices}"
    echo ""
    
    GGML_VK_VISIBLE_DEVICES="${devices}" zig build test --summary all 2>&1 | grep -E "Test|PASS|FAIL|Device|GPU|Intel|NVIDIA|GFLOPS" || true
    echo ""
}

# Enumerate devices first
echo -e "${BLUE}Enumerating available devices...${NC}"
zig build test --summary all 2>&1 | grep -A 20 "Enumerating Vulkan Devices" | head -30 || true
echo ""

case "${MODE}" in
    intel)
        echo -e "${YELLOW}Testing Intel Arc iGPU only${NC}"
        run_test "intel_only" "0" "Intel Arc iGPU Tests"
        ;;
    
    nvidia)
        echo -e "${YELLOW}Testing NVIDIA RTX 3060 only${NC}"
        run_test "nvidia_only" "1" "NVIDIA RTX 3060 Tests"
        ;;
    
    both)
        echo -e "${YELLOW}Testing both GPUs simultaneously${NC}"
        run_test "multi_gpu" "0,1" "Multi-GPU Tests (Intel + NVIDIA)"
        ;;
    
    all)
        echo -e "${YELLOW}Running complete test suite${NC}"
        echo ""
        
        # Test 1: Intel Arc only
        run_test "intel_single" "0" "Test 1/4: Intel Arc iGPU"
        
        # Test 2: NVIDIA only
        run_test "nvidia_single" "1" "Test 2/4: NVIDIA RTX 3060"
        
        # Test 3: Both GPUs
        run_test "multi_device" "0,1" "Test 3/4: Multi-GPU (Intel + NVIDIA)"
        
        # Test 4: Auto-select (no env var)
        echo -e "${GREEN}=== Test 4/4: Auto-Select (Default) ===${NC}"
        echo -e "GGML_VK_VISIBLE_DEVICES=(unset)"
        echo ""
        unset GGML_VK_VISIBLE_DEVICES
        zig build test --summary all 2>&1 | grep -E "Test|PASS|FAIL|Device|GPU" | head -30 || true
        echo ""
        ;;
    
    *)
        echo -e "${RED}Unknown mode: ${MODE}${NC}"
        echo -e "Usage: $0 [intel|nvidia|both|all]"
        exit 1
        ;;
esac

echo -e "${BLUE}================================${NC}"
echo -e "${GREEN}Test suite completed${NC}"
echo -e "${BLUE}================================${NC}"
