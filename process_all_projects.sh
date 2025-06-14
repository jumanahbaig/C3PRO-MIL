#!/bin/bash
for project in ../QuPath_MP_PDAC{100,200,300,400,500}/project.qpproj; do
    echo "Processing $project..."
    ./run_pipeline_02_batch_tiling.sh -p "$project"
    sleep 5
done
