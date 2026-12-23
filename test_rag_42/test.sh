#!/bin/sh
set -eu
dir=$(dirname "$0")
exe=${1:-./moulinette/moulinette-ubuntu}
for ref in AB BA; do
    echo "=== Ordre $ref | B au rang 1, A au rang 10 ==="
    "$exe" evaluate_student_search_results "$dir/student.json" "$dir/ref_$ref.json" --k 10 --max_context_length 2000
done
