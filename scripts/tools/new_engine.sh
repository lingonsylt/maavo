#!/usr/bin/env bash
# Starts a new engine as a copy of an existing one (docs/RUNBOOK_new_model.md, step 2): scripts/tools/new_engine.sh NAME "TITLE" [COMMIT]
#   NAME   lower-case letters and digits, e.g. inkling2: the folder, the namespace, the programs maavo-server-NAME and maavo-NAME-check
#   TITLE  as people write it, e.g. "Inkling 2"
#   COMMIT take the Gemma 4 engine from there (default HEAD). Once it has been optimised, name the last commit before that: the slow version is the template
# The copy builds and passes its CPU tests at once, still as the old model. Then replace its parts one by one.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../.."
name=${1:-} title=${2:-} base=${3:-HEAD} from=gemma4
[[ $name =~ ^[a-z][a-z0-9]*$ && $title =~ ^[A-Za-z0-9][A-Za-z0-9\ ._-]*$ ]] || { sed -n '2,7s/^# \?//p' "$0" >&2; exit 2; }
[[ ! -e src/models/$name ]] || { echo "src/models/$name exists already" >&2; exit 1; }
git archive "$base" src/models/$from tests/test_$from.cpp tests/test_gpu_$from.cpp tests/fixtures/$from | tar -x --transform "s/$from/$name/g" --exclude=kernels.sha256
cp scripts/engines/$from.sh "scripts/engines/$name.sh"
files=$(find "src/models/$name" "tests/test_$name.cpp" "tests/test_gpu_$name.cpp" "scripts/engines/$name.sh" -type f)
sed -i "s/$from/$name/g; s/${from^^}/${name^^}/g; s/Gemma 4 26B-A4B/$title/g; s/Gemma 4/$title/g" $files
sed -i "/^include(src\/models\/$from\/engine.cmake)/a include(src/models/$name/engine.cmake)" CMakeLists.txt
echo "Created src/models/$name, scripts/engines/$name.sh and its tests, and added it to CMakeLists.txt. Still to replace, besides the model itself:"
grep -n -i 'gemma' $files || true
