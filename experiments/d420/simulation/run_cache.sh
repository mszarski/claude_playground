set -eu
mkdir -p cache_logs
for i in {1..4}; do
  for v in $([ $((i%2)) -eq 1 ] && echo 'base cache' || echo 'cache base'); do
     echo "$i $v"
     bash env.sh cache.py "$v" fls_120k_cluttered_seabed fls_120k_thermocline_iso > "cache_logs/$v-$i.jsonl"
  done
done
