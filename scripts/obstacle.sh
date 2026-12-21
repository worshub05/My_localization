#!/usr/bin/env bash
# Drop a box in the running Gazebo world, or take it away again.
#   scripts/obstacle.sh add [x y]     (default: the x=11 cross aisle)
#   scripts/obstacle.sh remove
W=/world/warehouse_world
case "$1" in
  add)
    X=${2:-11.0}; Y=${3:-3.75}
    G="<geometry><box><size>0.3 0.3 0.6</size></box></geometry>"
    M="<material><ambient>1 0 0 1</ambient><diffuse>1 0 0 1</diffuse></material>"
    SDF="<sdf version='1.9'><model name='obstacle'><static>true</static><pose>$X $Y 0.3 0 0 0</pose><link name='l'><collision name='c'>$G</collision><visual name='v'>$G$M</visual></link></model></sdf>"
    gz service -s $W/create --reqtype gz.msgs.EntityFactory \
      --reptype gz.msgs.Boolean --timeout 3000 --req "sdf: \"$SDF\"" ;;
  remove)
    gz service -s $W/remove --reqtype gz.msgs.Entity \
      --reptype gz.msgs.Boolean --timeout 3000 --req 'name: "obstacle", type: MODEL' ;;
  *) echo "usage: $0 add [x y] | remove" ;;
esac
