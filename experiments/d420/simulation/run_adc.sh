set -e
for v in baseline tiled tiled baseline baseline tiled; do
    echo "$v"
    bash env.sh adc.py "$v" point_grid_flank_32 point_grid_flank_32 point_grid_flank_32 > "$v-$$-$RANDOM.jsonl"
done
