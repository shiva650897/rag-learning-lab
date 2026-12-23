#!/usr/bin/env bash
set -euo pipefail

python -m rag_lab.ingest_and_index

leave_output="$(python -m rag_lab.ask "How many days of annual leave are available?" --k 3)"
printf '%s\n' "$leave_output"
grep -q "hr_leave_policy.txt" <<< "$leave_output"
grep -q "18 working days" <<< "$leave_output"

insurance_output="$(python -m rag_lab.ask "Are parents covered by the standard employee insurance plan?" --k 3)"
printf '%s\n' "$insurance_output"
grep -q "insurance_policy.txt" <<< "$insurance_output"
grep -q "Parents are not included" <<< "$insurance_output"

printf '\nRAG ingestion and retrieval smoke test passed.\n'
