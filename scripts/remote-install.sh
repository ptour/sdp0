# Sourced by install.sh --remote. SSH handles credentials and host keys.
need git
need ssh
cd "$root"
[[ -d .git || -f .git ]] || fail "Use a Git checkout for --remote. For ZIP downloads see INSTALL.md."
revision=$(git rev-parse --verify HEAD)
git cat-file -e "$revision:install.sh" || fail "This commit has no installer."
printf 'Remote setup sends committed files from %s. Local edits and untracked files stay here.\n' "${revision:0:12}"
if [[ -z $device ]]; then
    read -r -p 'Build for CPU or NVIDIA GPU? [cpu/gpu]: ' choice || fail "No device selected."
    case $choice in
        [Cc][Pp][Uu]) device=--cpu ;;
        [Gg][Pp][Uu]|[Cc][Uu][Dd][Aa]) device=--gpu ;;
        *) fail "Choose cpu or gpu." ;;
    esac
fi
# Only fixed flags and a validated job count enter the remote command.
options="$device --prefix opt"
if [[ $custom_jobs == yes ]]; then options+=" --jobs $jobs"; fi
if [[ $offline == yes ]]; then options+=" --offline"; fi
if [[ $yes == yes ]]; then options+=" --yes"; fi
if [[ $device == --gpu ]]; then
    printf 'Use a Linux host with direct GPU access. For scheduled jobs see INSTALL.md.\n'
fi
read -r -p 'SSH destination (user@host or SSH alias): ' host || fail "No destination."
[[ $host =~ ^([a-zA-Z0-9_][a-zA-Z0-9_.-]*@)?[a-zA-Z0-9_][a-zA-Z0-9_.-]*$ ]] ||
    fail "Enter a user@host or SSH alias. Configure ports and jump hosts in ~/.ssh/config."
while true; do
    read -r -p 'New folder on the server (relative to home or absolute) [sdp0-remote]: ' dir ||
        fail "No folder selection."
    dir=${dir:-sdp0-remote}
    # SSH passes its command to the remote shell. Accept only simple path components.
    [[ $dir =~ ^/?[a-zA-Z0-9_][a-zA-Z0-9_.-]*(/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)*$ ]] ||
        fail "Use a simple path like sdp0-remote or /scratch/user/sdp0 without spaces or ~."
    printf 'Create %s on %s and install under %s/opt. Existing folders are never reused.\n' "$dir" "$host" "$dir"
    read -r -p "Send the source and run ./install.sh $options? [y/N] " answer || fail "Cancelled."
    [[ $answer =~ ^([yY]|[yY][eE][sS])$ ]] || fail "Cancelled before transfer."

    # Reserve the folder atomically. Exit 73 means the name was taken.
    if git archive "$revision" | ssh -T "$host" "
        umask 077
        mkdir '$dir' || { if test -e '$dir' || test -L '$dir'; then exit 73; fi; exit 1; }
        cd '$dir' && tar -xf -"; then
        break
    elif [[ ${PIPESTATUS[1]} == 73 ]]; then
        printf '%s already exists. Choose another folder or press Ctrl-C to stop.\n' "$dir" >&2
    else
        fail "Transfer failed. Check SSH, the parent directory and your quota."
    fi
done
printf 'To resume on the server: cd %s && TMPDIR="$PWD" ./install.sh %s\n' "$dir" "$options"
tty_flag=-T
if [[ -t 0 ]]; then tty_flag=-t; fi
ssh "$tty_flag" "$host" "cd '$dir' && export TMPDIR=\$PWD SDP0_REMOTE_SETUP=1 && ./install.sh $options" ||
    fail "Remote build failed. Connect with ssh $host, load any required modules and resume as above."
printf 'On your computer, connect with this command.\n  ssh %s\n' "$host"
printf 'Wait for the remote shell, then run the following block on the server.\n'
backend=crt
if [[ $device == --gpu ]]; then backend=gpu; fi
first_example "$backend" "$dir" opt/env.sh
