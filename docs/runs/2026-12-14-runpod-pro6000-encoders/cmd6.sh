set -u
. /root/common.sh
# fastvideo-rs: fasth3-omni-8step-taeh3 through the gold path (fv-gpucheck h3 gen), then the same without TAEH3
BIN=/root/t-fv/release/fv-gpucheck; O=/root/fvout; mkdir -p $O
gen() { n=$1; shift; echo "=== fv $n"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > /root/res/fv-$n.mem 2>/dev/null & MP=$!
  T0=$(date +%s%3N)
  (cd /root/fv && timeout 2400 $BIN --keep-going --mode fast --out $O/$n/gc h3 gen --weights /w/h3-base --ref-root /w/fasth3-omni-8step-v1 --h3-recipe fasth3-omni-8step --ref $IMG --prompt "$FROG" --seed 1024 --width 1344 --height 768 --num-frames 124 --clip-dir $O/$n/clip --text-cache $O/text-cache "$@") > /root/res/fv-$n.log 2>&1
  echo "fv $n exit $? wall $(( $(date +%s%3N) - T0 )) ms peak $(sort -n /root/res/fv-$n.mem | tail -1) MiB"; kill $MP
  tail -40 /root/res/fv-$n.log | cut -c1-240
  ls $O/$n/clip | head -3; ls $O/$n/clip | wc -l
  cp $O/$n/clip/output.mp4 /root/res/fv-$n.mp4 2>/dev/null; cp $O/$n/gc/*.json /root/res/ 2>/dev/null; for j in $O/$n/gc/*.json $O/$n/clip/*.json; do [ -f $j ] && cp $j /root/res/fv-$n-$(basename $j); done
  ffmpeg -loglevel error -y -i $O/$n/clip/output.mp4 -vf "select='eq(n\,0)+eq(n\,60)+eq(n\,120)',scale=448:-1,tile=3x1" -frames:v 1 -q:v 3 /root/res/fv-$n.jpg
  ffprobe -v error -show_entries stream=codec_type,codec_name,sample_rate,channels,width,height,nb_frames,duration -of compact $O/$n/clip/output.mp4
  ffmpeg -nostats -i $O/$n/clip/output.mp4 -af volumedetect -f null - 2>&1 | grep -E "mean_volume|max_volume"; }
gen taeh3 --taeh3-weights /w/auxiliary/tae/taeh3.safetensors
gen official
# the same latents? frames of both runs, PSNR over the PNGs
ls $O/taeh3/clip | grep -c png; ffmpeg -i $O/taeh3/clip/output.mp4 -i $O/official/clip/output.mp4 -lavfi psnr -f null - 2>&1 | grep -o "PSNR.*"
pack @PUT:res/c6.tgz@
