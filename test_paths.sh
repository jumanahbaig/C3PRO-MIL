#!/bin/bash

echo "=== PATH VERIFICATION TEST ==="
echo "Current directory: $(pwd)"
echo "Current directory basename: $(basename "$(pwd)")"
echo

# Test project path resolution
PROJECT_PATH="../QuPath_MP_PDAC100"
echo "Testing project path: $PROJECT_PATH"
if [ -d "$PROJECT_PATH" ]; then
    echo "✅ Project directory exists: $(realpath "$PROJECT_PATH")"
    
    if [ -f "$PROJECT_PATH/project.qpproj" ]; then
        echo "✅ QuPath project file found"
        
        DATA_DIR="$PROJECT_PATH/data"
        if [ -d "$DATA_DIR" ]; then
            echo "✅ Data directory exists"
            echo "   Subdirectories in data/:"
            ls -1 "$DATA_DIR" | head -5
        else
            echo "❌ Data directory not found: $DATA_DIR"
        fi
    else
        echo "❌ QuPath project file not found"
    fi
else
    echo "❌ Project directory not found: $PROJECT_PATH"
fi

echo

# Test tiles path resolution
TILES_DIR="output/tiles"
echo "Testing tiles path: $TILES_DIR"
if [ -d "$TILES_DIR" ]; then
    echo "✅ Tiles directory exists: $(realpath "$TILES_DIR")"
    
    tile_count=$(find "$TILES_DIR" -maxdepth 1 -type d | wc -l)
    echo "   Tile directories found: $((tile_count - 1))"  # -1 for the tiles dir itself
    
    echo "   Sample tile directories:"
    find "$TILES_DIR" -maxdepth 1 -type d -name "*000664-*" | head -3
else
    echo "❌ Tiles directory not found: $TILES_DIR"
fi

echo

# Test if we can extract slide names (simplified version)
if [ -d "$PROJECT_PATH/data" ]; then
    echo "Testing slide extraction from QuPath project..."
    
    slide_count=0
    for subdir in "$PROJECT_PATH/data"/*; do
        if [ -d "$subdir" ] && [[ $(basename "$subdir") =~ ^[0-9]+$ ]]; then
            server_json="$subdir/server.json"
            if [ -f "$server_json" ]; then
                echo "  Found server.json in: $(basename "$subdir")"
                ((slide_count++))
            fi
        fi
    done
    
    echo "✅ Found $slide_count slides in project"
fi

echo
echo "=== TEST COMPLETE ===" 