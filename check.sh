#!/bin/bash
N=${1:-20}
red=$(python3 -m pacai.capture --red capture-team-student --blue capture-team-baseline --ui null --num-games $N 2>&1 | grep "Record:")
blue=$(python3 -m pacai.capture --red capture-team-baseline --blue capture-team-student --ui null --num-games $N 2>&1 | grep "Record:")
echo "As red:  won $(echo "$red" | grep -o "red" | wc -l | tr -d ' ') of $N"
echo "As blue: won $(echo "$blue" | grep -o "blue" | wc -l | tr -d ' ') of $N"
