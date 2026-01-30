#!/usr/bin/env python3
"""
C3PRO-MIL Test Runner

Runs all tests (unit + integration) for the C3PRO-MIL pipeline.

Usage:
    # Run all tests
    python run_tests.py
    
    # Run only integration tests
    python run_tests.py --integration-only
    
    # Run only unit tests
    python run_tests.py --unit-only
    
    # Run with verbose output
    python run_tests.py --verbose
    
    # Generate HTML report
    python run_tests.py --html-report
"""

import sys
import unittest
from pathlib import Path
import argparse
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))


def discover_tests(test_dir='tests', pattern='test_*.py'):
    """
    Discover all tests in test directory
    
    Args:
        test_dir: Directory to search for tests
        pattern: File pattern to match
    
    Returns:
        TestSuite with discovered tests
    """
    loader = unittest.TestLoader()
    suite = loader.discover(test_dir, pattern=pattern)
    return suite


def run_unit_tests(verbose=True):
    """Run unit tests only"""
    print("="*60)
    print("RUNNING UNIT TESTS")
    print("="*60)
    
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Discover unit tests (excluding integration)
    unit_tests = loader.discover('tests', pattern='test_phase*.py')
    suite.addTests(unit_tests)
    
    # Also include validator tests
    validator_tests = loader.discover('tests', pattern='test_validator.py')
    suite.addTests(validator_tests)
    
    runner = unittest.TextTestRunner(verbosity=2 if verbose else 1)
    result = runner.run(suite)
    
    return result


def run_integration_tests(verbose=True):
    """Run integration tests only"""
    print("\n" + "="*60)
    print("RUNNING INTEGRATION TESTS")
    print("="*60)
    
    from tests.integration import run_integration_tests as run_tests
    result = run_tests(verbose=verbose)
    
    return result


def run_all_tests(verbose=True):
    """Run all tests"""
    print("="*60)
    print("C3PRO-MIL COMPREHENSIVE TEST SUITE")
    print("="*60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Run unit tests
    unit_result = run_unit_tests(verbose=verbose)
    
    # Run integration tests
    integration_result = run_integration_tests(verbose=verbose)
    
    # Print summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    total_run = unit_result.testsRun + integration_result.testsRun
    total_failures = len(unit_result.failures) + len(integration_result.failures)
    total_errors = len(unit_result.errors) + len(integration_result.errors)
    total_skipped = len(unit_result.skipped) + len(integration_result.skipped)
    
    print(f"Total tests run: {total_run}")
    print(f"  Unit tests: {unit_result.testsRun}")
    print(f"  Integration tests: {integration_result.testsRun}")
    print()
    print(f"Results:")
    print(f"  ✅ Passed: {total_run - total_failures - total_errors - total_skipped}")
    print(f"  ❌ Failed: {total_failures}")
    print(f"  ⚠️  Errors: {total_errors}")
    print(f"  ⏭️  Skipped: {total_skipped}")
    print()
    
    success = (total_failures == 0 and total_errors == 0)
    
    if success:
        print("✅ ALL TESTS PASSED!")
    else:
        print("❌ SOME TESTS FAILED")
    
    print(f"Completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    return success


def generate_json_report(unit_result, integration_result, output_file='test_results.json'):
    """Generate JSON test report"""
    report = {
        'timestamp': datetime.now().isoformat(),
        'summary': {
            'total_tests': unit_result.testsRun + integration_result.testsRun,
            'unit_tests': unit_result.testsRun,
            'integration_tests': integration_result.testsRun,
            'passed': (
                unit_result.testsRun + integration_result.testsRun -
                len(unit_result.failures) - len(integration_result.failures) -
                len(unit_result.errors) - len(integration_result.errors) -
                len(unit_result.skipped) - len(integration_result.skipped)
            ),
            'failed': len(unit_result.failures) + len(integration_result.failures),
            'errors': len(unit_result.errors) + len(integration_result.errors),
            'skipped': len(unit_result.skipped) + len(integration_result.skipped)
        },
        'unit_tests': {
            'run': unit_result.testsRun,
            'failures': [str(f[0]) for f in unit_result.failures],
            'errors': [str(e[0]) for e in unit_result.errors],
            'skipped': [str(s[0]) for s in unit_result.skipped]
        },
        'integration_tests': {
            'run': integration_result.testsRun,
            'failures': [str(f[0]) for f in integration_result.failures],
            'errors': [str(e[0]) for e in integration_result.errors],
            'skipped': [str(s[0]) for s in integration_result.skipped]
        }
    }
    
    output_path = Path(output_file)
    with open(output_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"\n📄 JSON report saved: {output_path}")
    
    return report


def main():
    """Main test runner"""
    parser = argparse.ArgumentParser(
        description='C3PRO-MIL Test Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all tests
  python run_tests.py
  
  # Run only integration tests
  python run_tests.py --integration-only
  
  # Run with JSON report
  python run_tests.py --json-report test_results.json
  
  # Quiet mode
  python run_tests.py --quiet
        """
    )
    
    parser.add_argument(
        '--unit-only',
        action='store_true',
        help='Run only unit tests'
    )
    
    parser.add_argument(
        '--integration-only',
        action='store_true',
        help='Run only integration tests'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Verbose output'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Minimal output'
    )
    
    parser.add_argument(
        '--json-report',
        metavar='FILE',
        help='Generate JSON report'
    )
    
    args = parser.parse_args()
    
    verbose = args.verbose or (not args.quiet)
    
    try:
        if args.unit_only:
            result = run_unit_tests(verbose=verbose)
            success = result.wasSuccessful()
        elif args.integration_only:
            result = run_integration_tests(verbose=verbose)
            success = result.wasSuccessful()
        else:
            success = run_all_tests(verbose=verbose)
            
            # Generate JSON report if requested
            if args.json_report:
                unit_result = run_unit_tests(verbose=False)
                integration_result = run_integration_tests(verbose=False)
                generate_json_report(unit_result, integration_result, args.json_report)
        
        return 0 if success else 1
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Tests interrupted by user")
        return 130
    except Exception as e:
        print(f"\n❌ Error running tests: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())
