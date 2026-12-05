#!/bin/bash

# Validate arguments
if [ "$#" -ne 1 ]; then
  echo "Usage: ./multirun <object>"
  exit 1
fi

INPUT_SHAPE="$1"

# The mesh's name without its folder or extension (zard.obj -> zard)
SHAPE_NAME="$(basename -- "$INPUT_SHAPE")"
SHAPE_NAME="${SHAPE_NAME%.*}"

# Find directory containing this script
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_DIR="$SCRIPT_DIR/multirun_configs"
SESSION="foldaball"

# Find all config files
shopt -s nullglob
CONFIGS=("$CONFIG_DIR"/*)

# Remove directories from config list
FILES=()
for config in "${CONFIGS[@]}"; do
  if [ -f "$config" ]; then
    FILES+=("$config")
  fi
done

# Check for configs
if [ "${#FILES[@]}" -eq 0 ]; then
  echo "No config files found in $CONFIG_DIR"
  exit 1
fi

echo "Found ${#FILES[@]} config files"

# Check if session is already running
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "A tmux session named '$SESSION' is already live."
  exit 1
fi

# Create session
tmux new-session -d -s "$SESSION"

# Create one pane per remaining config
for ((i = 1; i < ${#FILES[@]}; i++)); do
  tmux split-window -d -t "$SESSION"
done

# Arrange panes
tmux select-layout -t "$SESSION" tiled

# Get pane IDs
mapfile -t PANES < <(tmux list-panes -t "$SESSION" -F '#{pane_id}')

# Launch optimization in each pane
for i in "${!PANES[@]}"; do
  pane="${PANES[$i]}"
  config="${FILES[$i]}"

  # The config's name without its folder or extension, with anything odd turned into _ (it becomes part of a file name)
  config_name="$(basename -- "$config")"
  config_name="${config_name%.*}"
  config_name="${config_name//[^A-Za-z0-9._-]/_}"
  # output.name names the files and the run's folder: <mesh>_<config>_1/<mesh>_<config>.txt, ...
  run_name="${SHAPE_NAME}_${config_name}"

  echo "Launching $INPUT_SHAPE with $config (results named $run_name)"

  tmux send-keys -t "$pane" "cd ../" C-m
  tmux send-keys -t "$pane" "tiny -r optimize \"../../models/OBJ/naked/$INPUT_SHAPE\" -c \"$config\" -s output.name=$run_name" C-m
done

# Attach
tmux attach-session -t "$SESSION"