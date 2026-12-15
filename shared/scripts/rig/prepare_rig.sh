#!/usr/bin/env bash
# Bring the GPU rig host to the standard in shared/workspace/systems_prep.md. Idempotent; run as $account.
# usage: prepare_rig.sh            show what would change (nothing is touched)
#        prepare_rig.sh --apply    make the changes
# It does not install the OS, the NVIDIA driver, Docker or the container toolkit, build images, or set
# the BIOS: those are the numbered rebuild steps in systems_prep.md. Run check_rig.sh afterwards.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE="$(cd "$HERE/../../.." && pwd)"             # ~/llm_orchestration
SYS="$HERE/systemd"
# Only for hosts intentionally using the legacy systemd layout.
: "${RIG_DRIVER_BRANCH:?Run scripts/rig_preflight.py --summary first. Set RIG_DRIVER_BRANCH for legacy provisioning.}"
DRIVER_BRANCH="$RIG_DRIVER_BRANCH"
[[ $DRIVER_BRANCH =~ ^[0-9]+$ ]] || exit 2
account=$(id -un)
group=$(id -gn)
[[ $account =~ ^[a-z_][a-z0-9_-]*$ && $account != root && $group =~ ^[a-z_][a-z0-9_-]*$ && $HOME == /home/$account && $TREE == "$HOME/llm_orchestration" ]] || { echo "Legacy layout requires a standard non-root home and checkout" >&2; exit 2; }
rendered=$(mktemp -d)
trap 'rm -f "$rendered"/*.service; rmdir "$rendered"' EXIT
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
changes=0
step() {  # description, command...: run (or only report) a change
  local what=$1; shift
  changes=$((changes+1))
  if [ "$APPLY" = 1 ]; then echo "apply  $what"; "$@"; else echo "would  $what"; fi
}
install_file() {  # src dest mode
  cmp -s "$1" "$2" 2>/dev/null || step "install $2" sudo install -m "$3" "$1" "$2"
}

# updates only by hand: no unattended upgrades, the driver held at its branch
for t in apt-daily.timer apt-daily-upgrade.timer; do
  [ "$(systemctl is-enabled "$t" 2>/dev/null)" = "disabled" ] || step "disable $t" sudo systemctl disable --now "$t"
done
unheld=$(comm -23 <(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' '*nvidia*' 2>/dev/null |
  awk -v b="$DRIVER_BRANCH" '$1 ~ /^.i/ && $2 ~ b {sub(/:.*/, "", $2); print $2}' | sort -u) <(apt-mark showhold | sed 's/:.*//' | sort -u) | xargs)
[ -z "$unheld" ] || step "hold $unheld" sudo apt-mark hold $unheld

# power-profiles-daemon is started over D-Bus by GNOME (gsd-power) even when disabled, and puts the
# CPU governor back to powersave after rig-performance-tune runs; masking is the only way to stop it
[ "$(systemctl is-enabled power-profiles-daemon 2>/dev/null)" = "masked" ] ||
  step "mask power-profiles-daemon, governor performance" bash -c "sudo systemctl mask --now power-profiles-daemon && sudo /usr/local/sbin/rig-performance-tune.sh"

# rig units, tuning script and command
for u in rig-boot rig-guard rig-plan rig-power rig-performance-tune llm-bench llm-orchestration; do
  sed -e "s|/home/riguser|$HOME|g" -e "s/^User=riguser$/User=$account/" -e "s/^Group=riguser$/Group=$group/" "$SYS/$u.service" > "$rendered/$u.service"
  install_file "$rendered/$u.service" "/etc/systemd/system/$u.service" 644
done
install_file "$HERE/rig-performance-tune.sh" /usr/local/sbin/rig-performance-tune.sh 755
[ "$APPLY" = 1 ] && [ "$changes" -gt 0 ] && sudo systemctl daemon-reload
for u in rig-boot rig-guard rig-plan rig-power rig-performance-tune; do
  systemctl is-enabled --quiet "$u" 2>/dev/null || step "enable $u" sudo systemctl enable "$u"
done
[ "$(readlink -f /usr/local/bin/rig 2>/dev/null)" = "$HERE/rig.py" ] || step "link /usr/local/bin/rig" sudo ln -sfn "$HERE/rig.py" /usr/local/bin/rig

# memory: earlyoom RAM-only, low swappiness; never add swap
if ! cmp -s "$SYS/earlyoom.default" /etc/default/earlyoom 2>/dev/null; then
  step "earlyoom settings" bash -c "sudo install -m 644 '$SYS/earlyoom.default' /etc/default/earlyoom && sudo systemctl restart earlyoom"
fi
echo 'vm.swappiness = 10' | cmp -s - /etc/sysctl.d/99-llm-orchestration.conf 2>/dev/null ||
  step "vm.swappiness 10" bash -c "echo 'vm.swappiness = 10' | sudo tee /etc/sysctl.d/99-llm-orchestration.conf >/dev/null && sudo sysctl -q --system"

# time from the Pi only
# Provision time sync and optional NFS separately.
# Docker access and the NVIDIA runtime
id -nG $account | tr ' ' '\n' | grep -qx docker || step "add $account to the docker group" sudo usermod -aG docker $account
if command -v nvidia-ctk >/dev/null && ! grep -q nvidia-container-runtime /etc/docker/daemon.json 2>/dev/null; then
  step "docker nvidia runtime" bash -c "sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
fi

# orchestration venv and hot-set folders
VENV=/home/$account/llm-orchestration-venv
if ! "$VENV/bin/python" -c 'import requests, filelock' 2>/dev/null; then
  step "orchestration venv" bash -c "python3 -m venv '$VENV' && '$VENV/bin/pip' install -q -r '$TREE/requirements.txt'"
fi
if mountpoint -q /data && [ ! -d /data/model-hotset ]; then
  step "NVMe hot-set folder" bash -c "sudo mkdir -p /data/model-hotset && sudo chown $account:$group /data/model-hotset"
fi

if [ "$changes" = 0 ]; then echo "no changes: host matches the standard"
elif [ "$APPLY" = 1 ]; then echo "$changes change(s) applied; run check_rig.sh"
else echo "$changes change(s) to make; run with --apply"; fi
