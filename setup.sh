# Source this file (bash): `source setup.sh` (offline) or `source setup.sh --live [iface]`.
# Uses /opt/ros/humble if it exists, otherwise the repo's pixi env. No .bashrc needed.
GO2_LIO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export GO2_LIO_ROOT
# keep ROS logs and matplotlib cache inside the repo (not ~/.ros, ~/.cache, ~/.config)
export ROS_HOME="$GO2_LIO_ROOT/.ros" MPLCONFIGDIR="$GO2_LIO_ROOT/.cache/matplotlib"
if [ -f /opt/ros/humble/setup.bash ]; then
  source /opt/ros/humble/setup.bash
else
  export PIXI_CACHE_DIR="$GO2_LIO_ROOT/.cache/pixi" RATTLER_CACHE_DIR="$GO2_LIO_ROOT/.cache/rattler" PIXI_HOME="$GO2_LIO_ROOT/.tools/pixi_home"
  if [ -x "$GO2_LIO_ROOT/.tools/pixi" ]; then
    pixi_bin="$GO2_LIO_ROOT/.tools/pixi"
  else
    pixi_bin="$(command -v pixi)" || { echo "Install pixi or use ROS 2 Humble." >&2; return 1; }
  fi
  eval "$("$pixi_bin" shell-hook --manifest-path "$GO2_LIO_ROOT/pixi.toml")"
  unset pixi_bin
fi
[ -f "$GO2_LIO_ROOT/ws/install/setup.bash" ] && source "$GO2_LIO_ROOT/ws/install/setup.bash"
if [ "$1" = "--live" ]; then
  GO2_IFACE="${2:-enp56s0}"
  export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
  export CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$GO2_IFACE\" priority=\"default\" multicast=\"default\"/></Interfaces></General></Domain></CycloneDDS>"
  echo "live mode: CycloneDDS on $GO2_IFACE"
fi
