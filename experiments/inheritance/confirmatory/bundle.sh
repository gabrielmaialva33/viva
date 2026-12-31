#!/usr/bin/env bash
# Builds the folder that both nodes ran, and compares it with the one of the run: bundle.sh <new folder>
# Needs Gleam 1.20.0 and Erlang/OTP 28.5 in the PATH. The code comes from the commit, not from the working tree.
set -euo pipefail
commit=ae57afbed28f40ca86afb35437556125fbdace1b
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo=$(git -C "$here" rev-parse --show-toplevel)
mkdir "$1"
out=$(cd "$1" && pwd)
code=$(mktemp -d)
trap 'rm -rf "$code"' EXIT

git -C "$repo" archive "$commit" -- . ':!docs' ':!site' | tar -x -C "$code"
(cd "$code" && gleam export erlang-shipment >&2)
mkdir -p "$out/app" "$out/otp/lib"
cp -r "$code/build/erlang-shipment/." "$out/app/"

erlang=$(erl -noshell -eval 'io:put_chars(code:root_dir()), halt().')
cp -rL "$erlang/bin" "$erlang/erts-16.4" "$erlang/releases" "$out/otp/"
for library in kernel stdlib crypto compiler ssl public_key asn1 inets; do
  cp -rL "$erlang/lib/$library"-* "$out/otp/lib/"
done
rm -rf "$out"/otp/lib/*/{src,doc,examples,include} "$out"/otp/erts-16.4/{src,doc,include,lib}
cp "$here/shard.sh" "$here/node.sh" "$out/"
echo "$commit" > "$out/COMMIT"

cd "$out"
find . -type f ! -name MANIFEST -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > MANIFEST
# Erlang writes the build folder into each compiled module, so those are compared by the hash of their code.
# MODULES lists the ones the experiment reaches (backend.txt).
others() { grep -v ' \./app/.*\.beam$' "$1" | LC_ALL=C sort; }
if diff <(others "$here/MANIFEST") <(others MANIFEST) && diff "$here/MODULES" <(escript "$here/modules.escript" . | grep -F -f <(cut -d' ' -f3 "$here/MODULES")); then
  echo "same code, same Erlang and same scripts as in the run"
else
  echo "not the same: the lines above differ" >&2
  exit 1
fi
