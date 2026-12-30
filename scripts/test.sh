#!/bin/bash
# Runs the tests optimised (-O) in the debug configuration, so a rebuild after an edit
# recompiles only what changed (release's whole-module build recompiles every module it
# touches), and runs the test classes in parallel. Plain `swift test` is unoptimised and
# takes over ten minutes; this takes under a minute.
#
#   scripts/test.sh                      the whole suite (run it before every PR)
#   scripts/test.sh WalkerTests          one test target, while iterating
#   scripts/test.sh GaitTests ClimbTests some test classes (or Class/testMethod)
#
# Arguments are joined into one --filter pattern. Note that plain `swift build` shares
# .build/debug with this and rebuilds it unoptimised: run the app with -c release.
set -euo pipefail
cd "$(dirname "$0")/.."
args=(-Xswiftc -O --parallel)
if [ $# -gt 0 ]; then
    pattern=$(IFS='|'; echo "$*")
    args+=(--filter "$pattern")
fi
exec swift test "${args[@]}"
