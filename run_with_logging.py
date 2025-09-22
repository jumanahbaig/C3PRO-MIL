#!/usr/bin/env python3
"""
Run diagnosis stats with comprehensive logging

This wrapper script captures all stdout, stderr, and exceptions to log files
so you can see what happened even when running in screen sessions.

Usage:
    python run_with_logging.py --script 08_diagnosis_stats.py -- \
        --clustering-results global_clustering_results/final_clusters.csv \
        --output-dir test_output \
        --multivariate --debug-model
"""

import sys
import subprocess
import argparse
import time
from pathlib import Path
import traceback
from datetime import datetime

def run_with_comprehensive_logging(script_path, script_args, log_dir="logs"):
    """Run a script with comprehensive logging"""
    
    # Create log directory
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)
    
    # Create timestamped log files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_prefix = log_path / f"diagnosis_stats_{timestamp}"
    
    stdout_log = f"{log_prefix}_stdout.log"
    stderr_log = f"{log_prefix}_stderr.log"
    combined_log = f"{log_prefix}_combined.log"
    
    print(f"🔧 Running {script_path} with comprehensive logging...")
    print(f"📝 Logs will be saved to:")
    print(f"  • {stdout_log} - Standard output")
    print(f"  • {stderr_log} - Error output")
    print(f"  • {combined_log} - Combined output")
    print()
    
    # Build command
    cmd = [sys.executable, script_path] + script_args
    print(f"Command: {' '.join(cmd)}")
    print("=" * 60)
    
    start_time = time.time()
    
    try:
        # Run with real-time output and logging
        with open(stdout_log, 'w') as f_out, \
             open(stderr_log, 'w') as f_err, \
             open(combined_log, 'w') as f_combined:
            
            # Write header to log files
            header = f"Command: {' '.join(cmd)}\nStarted: {datetime.now()}\n" + "="*60 + "\n"
            f_out.write(header)
            f_err.write(header)
            f_combined.write(header)
            
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # Read output in real-time
            while True:
                stdout_line = process.stdout.readline()
                stderr_line = process.stderr.readline()
                
                if stdout_line:
                    print(stdout_line.rstrip())  # Show on console
                    f_out.write(stdout_line)    # Log to stdout file
                    f_combined.write(f"[OUT] {stdout_line}")  # Log to combined
                    f_out.flush()
                    f_combined.flush()
                
                if stderr_line:
                    print(f"❌ ERROR: {stderr_line.rstrip()}", file=sys.stderr)  # Show on console
                    f_err.write(stderr_line)    # Log to stderr file
                    f_combined.write(f"[ERR] {stderr_line}")  # Log to combined
                    f_err.flush()
                    f_combined.flush()
                
                # Check if process finished
                if process.poll() is not None:
                    break
            
            # Get any remaining output
            remaining_stdout, remaining_stderr = process.communicate()
            
            if remaining_stdout:
                print(remaining_stdout.rstrip())
                f_out.write(remaining_stdout)
                f_combined.write(f"[OUT] {remaining_stdout}")
            
            if remaining_stderr:
                print(f"❌ ERROR: {remaining_stderr.rstrip()}", file=sys.stderr)
                f_err.write(remaining_stderr)
                f_combined.write(f"[ERR] {remaining_stderr}")
            
            return_code = process.returncode
            
    except Exception as e:
        print(f"❌ Exception running script: {e}")
        with open(f"{log_prefix}_exception.log", 'w') as f:
            f.write(f"Exception: {e}\n")
            f.write(traceback.format_exc())
        return_code = -1
    
    end_time = time.time()
    duration = end_time - start_time
    
    # Write summary
    summary = f"""
{"="*60}
EXECUTION SUMMARY
{"="*60}
Script: {script_path}
Arguments: {' '.join(script_args)}
Start time: {datetime.fromtimestamp(start_time)}
End time: {datetime.fromtimestamp(end_time)}
Duration: {duration:.1f} seconds ({duration/60:.1f} minutes)
Return code: {return_code}
Status: {'SUCCESS' if return_code == 0 else 'FAILED'}

Log files:
  • {stdout_log}
  • {stderr_log}  
  • {combined_log}
"""
    
    print(summary)
    
    # Save summary
    with open(f"{log_prefix}_summary.txt", 'w') as f:
        f.write(summary)
    
    # Show any errors found
    stderr_path = Path(stderr_log)
    if stderr_path.exists() and stderr_path.stat().st_size > 0:
        print("⚠️ ERRORS DETECTED - Check stderr log:")
        print(f"tail -20 {stderr_log}")
        print()
        print("Last 10 lines of errors:")
        try:
            with open(stderr_log, 'r') as f:
                lines = f.readlines()
                for line in lines[-10:]:
                    print(f"  {line.rstrip()}")
        except:
            pass
    
    return return_code

def main():
    parser = argparse.ArgumentParser(description="Run script with comprehensive logging")
    parser.add_argument('--script', required=True, help='Python script to run')
    parser.add_argument('--log-dir', default='logs', help='Directory for log files')
    parser.add_argument('script_args', nargs='*', help='Arguments to pass to the script')
    
    args = parser.parse_args()
    
    return_code = run_with_comprehensive_logging(args.script, args.script_args, args.log_dir)
    sys.exit(return_code)

if __name__ == "__main__":
    main()
