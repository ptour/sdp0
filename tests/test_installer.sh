#!/usr/bin/env bash
# Exercise the SSH dialogue and the real Git transfer without contacting a server.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
export server="$tmp/server"
mkdir -p "$server/existing"
echo keep > "$server/existing/marker"
cat > "$tmp/ssh" <<'SSH'
#!/usr/bin/env bash
set -eu
[[ $2 == user@host ]]
cd "$server"
# Capture build arguments in place of compiling on the simulated server.
if [[ $3 == *'./install.sh '* ]]; then
    bash -c "${3/\.\/install.sh/echo}" > args
else
    bash -c "$3"
fi
SSH
chmod +x "$tmp/ssh"
export PATH="$tmp:$PATH"

printf 'cpu\nuser@host\nexisting\ny\nnew\ny\n' | ./install.sh --remote --offline --jobs 2 > "$tmp/cpu"
grep -Fq 'cd new &&' "$tmp/cpu"
grep -Fq 'source opt/env.sh &&' "$tmp/cpu"
grep -Fq -- '--backend crt --writeSolution y,X' "$tmp/cpu"
test "$(cat "$server/existing/marker")" = keep
test -x "$server/new/install.sh"
test ! -e "$server/new/.git"
test "$(cat "$server/args")" = '--cpu --prefix opt --jobs 2 --offline'
printf 'user@host\n\ny\n' | ./install.sh --remote --gpu --yes > "$tmp/gpu"
grep -Fq 'ssh user@host' "$tmp/gpu"
grep -Fq 'cd sdp0-remote &&' "$tmp/gpu"
grep -Fq -- '--backend gpu --writeSolution y,X' "$tmp/gpu"
grep -Fq 'cat runs/first-example/out.txt' "$tmp/gpu"
test -x "$server/sdp0-remote/install.sh"
test "$(cat "$server/args")" = '--gpu --prefix opt --yes'
if printf 'user@host\nunused\nn\n' | ./install.sh --remote --cpu; then exit 1; fi
test ! -e "$server/unused"
if ./install.sh --cpu --gpu; then exit 1; fi
