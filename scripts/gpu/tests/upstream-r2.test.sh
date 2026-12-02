#!/usr/bin/env bash
# The upstream pod's R2 trees (docs/adr/0019-fv-lab.md §21: the `r2:<tree>`
# step of scripts/gpu/upstream/pod.sh, lab/upstream.toml's `r2`), without a
# pod, a key or a network:
#   - pod.sh's r2_key_init and weights_r2 (cut from the script, run in a clean
#     bash with a fake python standing for r2-weights.py / r2-fetch.py): the
#     key leaves the environment at once (no child sees it), reaches the plan
#     step alone and in its environment only (never an argv, an output or a
#     file), the plan pins weights-r2.tsv's revision and is removed whatever
#     the fetch did, the fetch writes into $UW (never /workspace) with
#     --skip-trees '' and a status file; no key, an unfilled reference, a
#     tree not in the table, a bad name, a tree already there;
#   - pod.sh dispatches r2:<tree>, writes r2_key=<source> to box.txt and reads
#     the key nowhere else;
#   - the oracle references' own key (FV_ORACLE_R2_ACCESS_KEY_ID /
#     _SECRET_ACCESS_KEY, bucket fv-oracle-refs; ADR-0019 §24, owner
#     2026-12-02), read by r2_key_init the same way and used by
#     oracle_r2_publish alone (the r2up:<target>@<up7> step): the key
#     containment guard on pod.sh, checked on the script and on mutated
#     copies of it (each mutation must be caught), and oracle_r2_publish run
#     with a fake python: the oracle key (never the weights') in the publish
#     command's environment only, `--key-prefix FV_ORACLE_R2`, never in an
#     argv, an output or a file; no key, a 403;
#   - runpod-http.sh plan-upstream: the two Runpod secret references (never
#     values) for an r2:<tree> step whatever whitespace separates the steps,
#     none without one, beside the Hub token's;
#   - lab/upstream.toml gives sfwan13 its r2 step and 180 GB (as
#     scripts/gpu/oracle.sh did, until it went with the script path,
#     ADR-0019 §22.20);
#   - upstream/oracle.sh's oracle_wan22 / oracle_fastwan22 read their tree
#     from $UW when the r2 step completed it, else the volume's (ADR-0019 §22,
#     S6, as oracle_sfwan's §21.2), and lab/upstream.toml gives their targets
#     the r2 trees and the 210 GB disk.
#
#   bash scripts/gpu/tests/upstream-r2.test.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
POD="$ROOT/scripts/gpu/upstream/pod.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
fail=0
ok() { printf 'ok   %s\n' "$1"; }
bad() { printf 'FAIL %s\n' "$1" >&2; fail=1; }

for fn in r2_key_init weights_r2 oracle_r2_publish; do
  sed -n "/^$fn() {\$/,/^}\$/p" "$POD" >>"$TMP/fn.sh"
  grep -q "^$fn() {\$" "$TMP/fn.sh" || { echo "upstream-r2: no $fn in pod.sh" >&2; exit 2; }
done

# The key containment guard on a copy of pod.sh: prints one line per problem.
#  1. r2_key_init is the script's first command: after `set -uo pipefail` only
#     comments, its definition, then its call (a command substitution or a
#     child before it would inherit a key);
#  2. r2_key_init removes all four names from the environment before any
#     command substitution or child (no `$(` or backtick before its unset);
#  3. the key variables are cleared once the steps are done (the background
#     steps awaited first), all four;
#  4. the weights' key (FV_WEIGHTS_R2_*, R2_KEY_*) is read in r2_key_init and
#     weights_r2 only, the oracle key (FV_ORACLE_R2_*, O2_KEY_*) in
#     r2_key_init and oracle_r2_publish only;
#  5. in those functions a key's value is used on the guard line and in the
#     one command's assignment prefix, never in an argv, an echo or a file.
key_guard() { # <pod.sh>
  local f="$1" first def_end call
  first="$(awk '/^#/ || /^$/ { next } { print NR": "$0; if (++n == 2) exit }' "$f")"
  def_end="$(awk '/^r2_key_init\(\) \{$/ { d = 1 } d && /^}$/ { print NR; exit }' "$f")"
  call="$(grep -nx 'r2_key_init' "$f" | cut -d: -f1)"
  [[ "$(sed -n 1p <<<"$first")" == *": set -uo pipefail" && "$(sed -n 2p <<<"$first")" == *": r2_key_init() {" \
    && -n "$def_end" && "$call" == "$((def_end + 1))" ]] || echo "r2_key_init is not the first command ($first; def ends $def_end, call $call)"
  local body unset_line
  body="$(sed -n '/^r2_key_init() {$/,/^}$/p' "$f")"
  unset_line="$(grep -n '^  unset ' <<<"$body" | head -1)"
  if [[ "$unset_line" != *FV_WEIGHTS_R2_ACCESS_KEY_ID*FV_WEIGHTS_R2_SECRET_ACCESS_KEY*FV_ORACLE_R2_ACCESS_KEY_ID*FV_ORACLE_R2_SECRET_ACCESS_KEY* ]]; then
    echo "r2_key_init does not unset all four key variables in one line ($unset_line)"
  elif head -n "$(( ${unset_line%%:*} - 1 ))" <<<"$body" | grep -vE '^ *#' | grep -qE '\$\(|`'; then
    echo "r2_key_init substitutes a command before it unsets the keys"
  fi
  grep -A1 -x '\[\[ -n "\$bg" \]\] && wait "\$bg"' "$f" | grep -qx 'unset R2_KEY_ID R2_KEY_SECRET O2_KEY_ID O2_KEY_SECRET' \
    || echo "the key is not cleared after the steps"
  awk '/^r2_key_init\(\) \{$/,/^}$/ { next } /^weights_r2\(\) \{$/,/^}$/ { next } /^unset R2_KEY_ID R2_KEY_SECRET O2_KEY_ID O2_KEY_SECRET$/ { next } /FV_WEIGHTS_R2_|R2_KEY_ID|R2_KEY_SECRET/ && !/^ *#/ { print "the weights key outside r2_key_init / weights_r2: " $0 }' "$f"
  awk '/^r2_key_init\(\) \{$/,/^}$/ { next } /^oracle_r2_publish\(\) \{$/,/^}$/ { next } /^unset R2_KEY_ID R2_KEY_SECRET O2_KEY_ID O2_KEY_SECRET$/ { next } /FV_ORACLE_R2_|O2_KEY_ID|O2_KEY_SECRET/ && !/^ *#/ { print "the oracle key outside r2_key_init / oracle_r2_publish: " $0 }' "$f"
  # 5. Values only on the guard line and the command's assignment prefix.
  local fn pat ok
  for fn in "weights_r2:R2_KEY_ID|R2_KEY_SECRET" "oracle_r2_publish:O2_KEY_ID|O2_KEY_SECRET"; do
    pat="${fn#*:}"
    sed -n "/^${fn%%:*}() {\$/,/^}\$/p" "$f" | grep -E "$pat" | grep -vE '^ *#' \
      | grep -vE '^ *\[\[ -n "\$\{(R2|O2)_KEY_ID:-\}" && -n "\$\{(R2|O2)_KEY_SECRET:-\}" \]\] \\$' \
      | grep -vE '^ *FV_(WEIGHTS|ORACLE)_R2_ACCESS_KEY_ID="\$(R2|O2)_KEY_ID" FV_(WEIGHTS|ORACLE)_R2_SECRET_ACCESS_KEY="\$(R2|O2)_KEY_SECRET" \\$' \
      | sed "s/^/${fn%%:*} uses a key value outside its guard and its command's environment: /"
  done
  return 0
}
problems="$(key_guard "$POD")"
[[ -z "$problems" ]] && ok "pod.sh: the key containment guard (both key pairs) holds" || bad "pod.sh key containment: $problems"
# Mutations of a copy: each must be caught by the guard (a guard that passes a
# broken script guards nothing).
mutate() { # <name> <sed script> <expected fragment of the problem>
  local name="$1" script="$2" want="$3" m out
  m="$TMP/mutant.sh"
  sed -e "$script" "$POD" >"$m"
  cmp -s "$m" "$POD" && { bad "mutation '$name' changed nothing"; return; }
  out="$(key_guard "$m")"
  [[ "$out" == *"$want"* ]] && ok "mutation '$name' is caught" || bad "mutation '$name' is not caught (wanted '$want'): $out"
}
mutate "a command substitution before the call" 's/^r2_key_init$/_early="$(true)"\nr2_key_init/' "r2_key_init is not the first command"
mutate "the oracle names left in the environment" 's/ FV_ORACLE_R2_ACCESS_KEY_ID FV_ORACLE_R2_SECRET_ACCESS_KEY$//' "does not unset all four"
mutate "the weights names left in the environment" 's/^  unset FV_WEIGHTS_R2_ACCESS_KEY_ID FV_WEIGHTS_R2_SECRET_ACCESS_KEY /  unset /' "does not unset all four"
mutate "a command substitution before the unset" 's/^  unset FV_WEIGHTS_R2_ACCESS_KEY_ID/  _x="$(date)"\n&/' "substitutes a command before it unsets"
mutate "the oracle key not cleared after the steps" 's/^unset R2_KEY_ID R2_KEY_SECRET O2_KEY_ID O2_KEY_SECRET$/unset R2_KEY_ID R2_KEY_SECRET/' "not cleared after the steps"
mutate "the oracle key read in a step" 's/^    echo "oracle_r2_key=\$O2_KEY_SRC"$/    echo "oracle_r2_key=$O2_KEY_SRC id=${O2_KEY_ID}"/' "the oracle key outside"
mutate "the weights key read in the publish step" 's/--key-prefix FV_ORACLE_R2 publish-dir/--key-prefix FV_ORACLE_R2 publish-dir --note "$R2_KEY_ID"/' "the weights key outside"
mutate "the oracle key in the publish argv" 's/--key-prefix FV_ORACLE_R2 publish-dir/--key-prefix FV_ORACLE_R2 --access "$O2_KEY_ID" publish-dir/' "uses a key value outside its guard"
mutate "the oracle key echoed by the publish step" 's/^  rm -rf "\$dir" \&\& mkdir -p "\$dir" || return 1$/  echo "key $O2_KEY_SECRET"\n&/' "uses a key value outside its guard"
mutate "the weights key in the plan argv" 's/"\$py" "\$root\/scripts\/gpu\/r2-weights.py" plan/"$py" "$root\/scripts\/gpu\/r2-weights.py" --x "$R2_KEY_SECRET" plan/' "uses a key value outside its guard"
grep -qE '^ +r2:\*\) weights_r2 "\$\{s#r2:\}" ;;$' "$POD" && ok "pod.sh dispatches r2:<tree> to weights_r2" \
  || bad "pod.sh dispatches r2:<tree>"
grep -qE '^ +r2up:\*\) oracle_r2_publish "\$\{s#r2up:\}" ;;' "$POD" && ok "pod.sh dispatches r2up:<spec> to oracle_r2_publish" \
  || bad "pod.sh dispatches r2up:<spec>"
grep -qE '^ +echo "r2_key=\$R2_KEY_SRC"$' "$POD" && ok "info_box writes r2_key=\$R2_KEY_SRC" || bad "info_box writes r2_key="
grep -qE '^ +echo "oracle_r2_key=\$O2_KEY_SRC"$' "$POD" && ok "info_box writes oracle_r2_key=\$O2_KEY_SRC" || bad "info_box writes oracle_r2_key="

# The plan's default directory (UP_R2_STATE unset): absolute, off the volume,
# outside both runs directories runpod-http.sh's upstream start command serves
# (/root/runs with UP_LOCAL=1, the default; /workspace/runs otherwise) and
# fv-lab's (src/upstream-start.sh.in).
def_state="$(sed -n 's/^  state="\${UP_R2_STATE:-\(.*\)}"$/\1/p' "$POD")"
served_runs="$(sed -n 's/^OUT=\(.*\)\/upstream\/@TAG@$/\1/p' "$ROOT/crates/fastvideo-lab/src/upstream-start.sh.in")"
[[ "$def_state" == /* && "$def_state" != *'$'* && "$served_runs" == /root/runs \
  && "$def_state/" != /root/runs/* && "$def_state/" != /workspace/* ]] \
  && grep -qF 'local tag="$1" runs=/workspace/runs' "$ROOT/scripts/gpu/runpod-http.sh" \
  && grep -qF '[[ "${UP_LOCAL:-1}" == 1 ]] && runs=/root/runs' "$ROOT/scripts/gpu/runpod-http.sh" \
  && ok "the plan's default directory $def_state: off the volume, outside the served runs" \
  || bad "the plan's default directory '$def_state' (served: '$served_runs')"

# A fake repository root for $HERE/../../..: the real weights-r2.tsv.
REPO="$TMP/repo"
mkdir -p "$REPO/scripts/gpu/upstream"
cp "$ROOT/scripts/gpu/weights-r2.tsv" "$REPO/scripts/gpu/"
REV="$(awk -F'\t' '$1 == "sfwan21-1.3b" { print $2; exit }' "$ROOT/scripts/gpu/weights-r2.tsv")"
[[ -n "$REV" ]] || { echo "upstream-r2: sfwan21-1.3b is not in weights-r2.tsv" >&2; exit 2; }
# The fake python ($UP/tools/bin/python): logs each call's argv and whether
# the key is in its env (never the values), writes the plan, and the fetch a
# complete tree (unless $TMP/fail-fetch exists).
UP="$TMP/up"
mkdir -p "$UP/tools/bin"
# The pod's layout: the start command serves $RUNS, pod.sh's $OUT is
# $RUNS/upstream/<tag>; the plan's marker stands for its presigned URLs.
RUNS="$TMP/runs" O="$TMP/runs/upstream/tag" MARK="X-Amz-Signature=FAKEsig0123456789"
cat >"$UP/tools/bin/python" <<EOF
#!/usr/bin/env bash
log="$TMP/calls.log"
printf 'argv:' >>"\$log"; printf ' %s' "\$@" >>"\$log"; echo >>"\$log"
echo "env: id=\${FV_WEIGHTS_R2_ACCESS_KEY_ID:+set} secret=\${FV_WEIGHTS_R2_SECRET_ACCESS_KEY:+set} skip=\${FV_R2_SKIP_TREES-unset}" >>"\$log"
echo "oenv: oid=\${FV_ORACLE_R2_ACCESS_KEY_ID:+set} osecret=\${FV_ORACLE_R2_SECRET_ACCESS_KEY:+set} wid=\${FV_WEIGHTS_R2_ACCESS_KEY_ID:+set} bucket=\${FV_ORACLE_R2_BUCKET-unset}" >>"$TMP/oenv.log"
env >"$TMP/env.\$(basename "\$1")"
case "\$(basename "\$1")" in
  r2-weights.py)
    out=""; prev=""; for a in "\$@"; do [[ "\$prev" == --out ]] && out="\$a"; prev="\$a"; done
    if [[ " \$* " == *" publish-dir "* ]]; then
      [[ -e "$TMP/fail-publish" ]] && { echo "publish-dir: PUT oracle/t/1234567/reference.json: HTTP 403 AccessDenied"; exit 1; }
      echo "published oracle/t/1234567"; exit 0
    fi
    echo '{"url":"https://r2.example/x?$MARK"}' >"\$out"
    if [[ -e "$TMP/slow-plan" ]]; then sleep 30; fi ;;
  r2-fetch.py)
    [[ -e "$TMP/fail-fetch" ]] && { echo "FAILED sfwan21-1.3b: r2 503"; exit 1; }
    root=""; status=""; plan=""; prev=""
    for a in "\$@"; do [[ "\$prev" == --root ]] && root="\$a"; [[ "\$prev" == --status ]] && status="\$a"; [[ "\$prev" == --plan ]] && plan="\$a"; prev="\$a"; done
    cp "\$plan" "$TMP/plan-seen.json" 2>/dev/null
    mkdir -p "\$root/sfwan21-1.3b"; : >"\$root/sfwan21-1.3b/.complete"; echo "$REV" >"\$root/sfwan21-1.3b/.fv-revision"
    echo '{"state":"done"}' >"\$status" ;;
esac
EOF
chmod +x "$UP/tools/bin/python"

ID=AKIDtest0123 SECRET=secretvalue4567
# run <name> <uw> <tree> [K=V …]: r2_key_init then weights_r2 <tree> with the
# key env given; the output, the exit status, and what a child sees of the key.
run() {
  local name="$1" uw="$2" tree="$3"
  shift 3
  rm -rf "$RUNS" "$TMP/state" "$TMP/calls.log" "$TMP"/env.* "$TMP/plan-seen.json"
  mkdir -p "$O"
  set +e
  OUTPUT="$(env -i PATH="$PATH" HOME="$TMP" "$@" bash -c '
    . "$1"
    HERE="$2/scripts/gpu/upstream" UP="$3" UW="$4" OUT="$5" UP_R2_STATE="${UP_R2_STATE:-$6}" UP_CELL_TIMEOUT_S=60
    r2_key_init
    echo "src=$R2_KEY_SRC"
    echo "osrc=$O2_KEY_SRC"
    bash -c "echo child: id=\${FV_WEIGHTS_R2_ACCESS_KEY_ID-unset} secret=\${FV_WEIGHTS_R2_SECRET_ACCESS_KEY-unset}"
    bash -c "echo ochild: id=\${FV_ORACLE_R2_ACCESS_KEY_ID-unset} secret=\${FV_ORACLE_R2_SECRET_ACCESS_KEY-unset}"
    weights_r2 "$7"
  ' _ "$TMP/fn.sh" "$REPO" "$UP" "$uw" "$O" "$TMP/state" "$tree" 2>&1)"
  RC=$?
  set -e
  # The key's values and the plan's URLs: in no output, no argv, no file the
  # run left (the served runs directory, the calls, $UW, the state directory).
  local leak
  leak="$(grep -rlF -e "$ID" -e "$SECRET" -e "$MARK" "$RUNS" "$TMP/calls.log" "$uw" "$TMP/state" 2>/dev/null || true)"
  [[ "$OUTPUT" != *"$ID"* && "$OUTPUT" != *"$SECRET"* && "$OUTPUT" != *"$MARK"* && -z "$leak" ]] \
    && ok "$name: the key's values and the plan's URLs in no output, argv or file" || bad "$name: the key or the plan leaked ($leak)"
}
KEY=(FV_WEIGHTS_R2_ACCESS_KEY_ID="$ID" FV_WEIGHTS_R2_SECRET_ACCESS_KEY="$SECRET")

# 1. The key, a fetch.
run "fetch" "$TMP/uw" sfwan21-1.3b "${KEY[@]}"
[[ "$RC" == 0 ]] && ok "fetch: exit 0" || bad "fetch: exit $RC: $OUTPUT"
grep -qx 'src=env' <<<"$OUTPUT" && ok "fetch: r2_key=env" || bad "fetch: $OUTPUT"
grep -qx 'child: id=unset secret=unset' <<<"$OUTPUT" && ok "fetch: no child sees the key" || bad "fetch: a child sees the key: $OUTPUT"
grep -qx 'osrc=none' <<<"$OUTPUT" && grep -qx 'ochild: id=unset secret=unset' <<<"$OUTPUT" && ok "fetch: no oracle key given, none seen" || bad "fetch: oracle key state: $OUTPUT"
grep -qx "argv: $REPO/scripts/gpu/upstream/../../../scripts/gpu/r2-weights.py plan sfwan21-1.3b@$REV --pin $REPO/scripts/gpu/upstream/../../../scripts/gpu/weights-r2.tsv --ttl 660 --out $TMP/state/plan-sfwan21-1.3b.json" "$TMP/calls.log" \
  && ok "fetch: the plan pins weights-r2.tsv's revision" || bad "fetch: plan argv: $(cat "$TMP/calls.log")"
[[ "$(sed -n 2p "$TMP/calls.log")" == "env: id=set secret=set skip=unset" ]] && ok "fetch: the plan step has the key" \
  || bad "fetch: plan env: $(sed -n 2p "$TMP/calls.log")"
grep -qx "argv: $REPO/scripts/gpu/upstream/../../../scripts/gpu/r2-fetch.py --root $TMP/uw --plan $TMP/state/plan-sfwan21-1.3b.json --skip-trees  --status $O/r2-sfwan21-1.3b.json" "$TMP/calls.log" \
  && ok "fetch: r2-fetch.py into \$UW, every tree, a status file" || bad "fetch: fetch argv: $(cat "$TMP/calls.log")"
[[ "$(sed -n 4p "$TMP/calls.log")" == "env: id= secret= skip=unset" ]] && ok "fetch: the fetch step has no key" \
  || bad "fetch: fetch env: $(sed -n 4p "$TMP/calls.log")"
! grep -q FV_WEIGHTS_R2_ "$TMP/env.r2-fetch.py" && ok "fetch: no key name in the fetch's environment" || bad "fetch: key in the fetch's env"
[[ -f "$TMP/plan-seen.json" && ! -e "$TMP/state/plan-sfwan21-1.3b.json" ]] && ok "fetch: the plan existed for the fetch, removed after" \
  || bad "fetch: plan lifecycle"
[[ "$(stat -c %a "$TMP/state")" == 700 ]] && ok "fetch: the plan's directory is private (700)" || bad "fetch: state mode $(stat -c %a "$TMP/state")"
[[ -f "$TMP/uw/sfwan21-1.3b/.complete" && -f "$O/r2-sfwan21-1.3b.json" ]] && ok "fetch: the tree in \$UW, the status in \$OUT" \
  || bad "fetch: no tree or status"
# 2. Already there at its revision: nothing called, no key needed.
run "present" "$TMP/uw" sfwan21-1.3b
[[ "$RC" == 0 && ! -s "$TMP/calls.log" ]] && grep -q "already at $TMP/uw/sfwan21-1.3b" <<<"$OUTPUT" \
  && ok "present: kept, nothing fetched" || bad "present: rc $RC, $OUTPUT"
# 3. A failed fetch: the step fails, the plan is still removed.
rm -rf "$TMP/uw"; : >"$TMP/fail-fetch"
run "failed fetch" "$TMP/uw" sfwan21-1.3b "${KEY[@]}"
[[ "$RC" != 0 && ! -e "$TMP/state/plan-sfwan21-1.3b.json" ]] && grep -q 'r2-fetch.py exit 1' <<<"$OUTPUT" \
  && ok "failed fetch: fails, the plan removed" || bad "failed fetch: rc $RC, $OUTPUT"
rm -f "$TMP/fail-fetch"
# 4. No usable key: nothing called, the step fails naming the secrets.
for c in "no env::none" \
  "unfilled references:FV_WEIGHTS_R2_ACCESS_KEY_ID={{ RUNPOD_SECRET_fv_r2_access_key_id }} FV_WEIGHTS_R2_SECRET_ACCESS_KEY={{ RUNPOD_SECRET_fv_r2_secret_access_key }}:none (env: unfilled secret reference)" \
  "the id only:FV_WEIGHTS_R2_ACCESS_KEY_ID=$ID:none (env: incomplete)" \
  "blank:FV_WEIGHTS_R2_ACCESS_KEY_ID= FV_WEIGHTS_R2_SECRET_ACCESS_KEY= :none (env: incomplete)"; do
  IFS=: read -r name kv want <<<"$c"
  args=()
  if [[ "$kv" == *'{{'* ]]; then
    args=(FV_WEIGHTS_R2_ACCESS_KEY_ID='{{ RUNPOD_SECRET_fv_r2_access_key_id }}' FV_WEIGHTS_R2_SECRET_ACCESS_KEY='{{ RUNPOD_SECRET_fv_r2_secret_access_key }}')
  elif [[ -n "$kv" ]]; then
    read -r -a args <<<"$kv"
  fi
  run "$name" "$TMP/uw" sfwan21-1.3b ${args[@]+"${args[@]}"}
  [[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && grep -qx "src=$want" <<<"$OUTPUT" && grep -q 'no R2 key in the pod.s env' <<<"$OUTPUT" \
    && ok "$name: r2_key=$want, nothing fetched" || bad "$name: rc $RC, $OUTPUT"
done
# 5. Refused before anything: a tree the table lacks, a bad name, $UW on the volume.
run "unpublished" "$TMP/uw" no-such-tree "${KEY[@]}"
[[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && grep -q 'not in scripts/gpu/weights-r2.tsv' <<<"$OUTPUT" \
  && ok "unpublished: refused" || bad "unpublished: rc $RC, $OUTPUT"
for t in ../x /abs 'a b' a/../b; do
  run "name $t" "$TMP/uw" "$t" "${KEY[@]}"
  [[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && grep -q 'not a tree name' <<<"$OUTPUT" \
    && ok "name '$t': refused" || bad "name '$t': rc $RC, $OUTPUT"
done
run "on the volume" /workspace/upstream/weights sfwan21-1.3b "${KEY[@]}"
[[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && grep -q 'is on the volume' <<<"$OUTPUT" \
  && ok "on the volume: refused" || bad "on the volume: rc $RC, $OUTPUT"
# 6. The tree's parent resolves through a link inside $UW: onto the volume, or
#    outside $UW. Refused before anything.
rm -rf "$TMP/uw"; mkdir -p "$TMP/uw" "$TMP/elsewhere"
ln -s /workspace/weights/auxiliary "$TMP/uw/auxiliary"
run "parent on the volume" "$TMP/uw" auxiliary/ncii-light-guard "${KEY[@]}"
[[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && grep -q 'its parent resolves to /workspace/weights/auxiliary/' <<<"$OUTPUT" \
  && ok "parent through a link onto the volume: refused" || bad "parent on the volume: rc $RC, $OUTPUT"
rm "$TMP/uw/auxiliary"; ln -s "$TMP/elsewhere" "$TMP/uw/auxiliary"
run "parent outside \$UW" "$TMP/uw" auxiliary/ncii-light-guard "${KEY[@]}"
[[ "$RC" != 0 && ! -s "$TMP/calls.log" && -z "$(ls -A "$TMP/elsewhere")" ]] && grep -q 'outside' <<<"$OUTPUT" \
  && ok "parent through a link outside \$UW: refused, nothing written there" || bad "parent outside: rc $RC, $OUTPUT"
rm -rf "$TMP/uw"
# 7. The plan step under a time limit: a hung plan is killed, its file removed.
: >"$TMP/slow-plan"
t0=$SECONDS
run "hung plan" "$TMP/uw" sfwan21-1.3b "${KEY[@]}" UP_R2_PLAN_TIMEOUT_S=1
rm -f "$TMP/slow-plan"
[[ "$RC" != 0 && $((SECONDS - t0)) -lt 20 && -z "$(ls -A "$TMP/state" 2>/dev/null)" ]] && ! grep -q r2-fetch.py "$TMP/calls.log" \
  && grep -q 'r2-weights.py plan failed (exit 124)' <<<"$OUTPUT" \
  && ok "hung plan: killed by the timeout, the plan removed, nothing fetched" || bad "hung plan: rc $RC after $((SECONDS - t0)) s, $OUTPUT"
# 8. The state directory in the served runs directory or on the volume: refused.
for st in "$RUNS/r2" "$O/.r2" /workspace/r2-state; do
  run "state $st" "$TMP/uw" sfwan21-1.3b "${KEY[@]}" UP_R2_STATE="$st"
  [[ "$RC" != 0 && ! -s "$TMP/calls.log" && ! -e "$st" ]] && grep -q 'is in the served' <<<"$OUTPUT" \
    && ok "state $st: refused, nothing made" || bad "state $st: rc $RC, $OUTPUT"
done

# The oracle references' key (ADR-0019 §24, owner 2026-12-02): r2_key_init
# reads it beside the weights' and unsets both at once.
OID=ORACLEid0123 OSECRET=oraclesecret4567
OKEY=(FV_ORACLE_R2_ACCESS_KEY_ID="$OID" FV_ORACLE_R2_SECRET_ACCESS_KEY="$OSECRET")
run "both keys" "$TMP/uw" sfwan21-1.3b "${KEY[@]}" "${OKEY[@]}"
[[ "$RC" == 0 ]] && grep -qx 'src=env' <<<"$OUTPUT" && grep -qx 'osrc=env' <<<"$OUTPUT" \
  && grep -qx 'child: id=unset secret=unset' <<<"$OUTPUT" && grep -qx 'ochild: id=unset secret=unset' <<<"$OUTPUT" \
  && [[ "$OUTPUT" != *"$OID"* && "$OUTPUT" != *"$OSECRET"* ]] \
  && ok "both keys: each read, neither seen by a child or printed" || bad "both keys: rc $RC, $OUTPUT"
[[ "$(sed -n 2p "$TMP/calls.log")" == "env: id=set secret=set skip=unset" && "$(sed -n 1p "$TMP/oenv.log")" == "oenv: oid= osecret= wid=set bucket=unset" ]] \
  && ok "both keys: the weights' plan step has the weights' key alone" || bad "both keys: plan env: $(sed -n 2p "$TMP/calls.log") / $(cat "$TMP/oenv.log")"
for c in "oracle unfilled references:none (env: unfilled secret reference)" "oracle id only:none (env: incomplete)" "oracle blank:none (env: incomplete)"; do
  name="${c%%:*}" want="${c#*:}"
  case "$name" in
    "oracle unfilled references") args=(FV_ORACLE_R2_ACCESS_KEY_ID='{{ RUNPOD_SECRET_fv_oracle_r2_access_key_id }}' FV_ORACLE_R2_SECRET_ACCESS_KEY='{{ RUNPOD_SECRET_fv_oracle_r2_secret_access_key }}') ;;
    "oracle id only") args=(FV_ORACLE_R2_ACCESS_KEY_ID="$OID") ;;
    *) args=(FV_ORACLE_R2_ACCESS_KEY_ID= FV_ORACLE_R2_SECRET_ACCESS_KEY=" ") ;;
  esac
  run "$name" "$TMP/uw" sfwan21-1.3b "${KEY[@]}" "${args[@]}"
  grep -qx "osrc=$want" <<<"$OUTPUT" && grep -qx 'src=env' <<<"$OUTPUT" && ok "$name: oracle_r2_key=$want, the weights' key unaffected" || bad "$name: $OUTPUT"
done
# The weights' key alone is not the oracle key.
run "weights key only" "$TMP/uw" sfwan21-1.3b "${KEY[@]}"
grep -qx 'osrc=none' <<<"$OUTPUT" && ok "weights key only: no oracle key" || bad "weights key only: $OUTPUT"

# oracle_r2_publish (the r2up:<target>@<up7> step), cut from the script and run
# with the fake python standing for r2-weights.py: the oracle key in its
# environment alone, `--key-prefix FV_ORACLE_R2`, never an argv, an output or
# a file; no oracle key, a 403.
pub() { # <name> <spec> [K=V …]: r2_key_init then oracle_r2_publish
  local name="$1" spec="$2"
  shift 2
  rm -rf "$RUNS" "$TMP/calls.log" "$TMP/oenv.log" "$TMP"/env.*
  mkdir -p "$O/oracle-t"
  printf 'dump' >"$O/oracle-t/oracle-dump.tar"
  set +e
  OUTPUT="$(env -i PATH="$PATH" HOME="$TMP" "$@" bash -c '
    . "$1"
    HERE="$2/scripts/gpu/upstream" UP="$3" OUT="$4" UP_CELL_TIMEOUT_S=60 FV_UPSTREAM_IMAGE=img:test
    r2_key_init
    oracle_r2_publish "$5"
  ' _ "$TMP/fn.sh" "$REPO" "$UP" "$O" "$spec" 2>&1)"
  RC=$?
  set -e
  local leak
  leak="$(grep -rlF -e "$ID" -e "$SECRET" -e "$OID" -e "$OSECRET" "$RUNS" "$TMP/calls.log" "$TMP/oenv.log" 2>/dev/null || true)"
  [[ "$OUTPUT" != *"$ID"* && "$OUTPUT" != *"$SECRET"* && "$OUTPUT" != *"$OID"* && "$OUTPUT" != *"$OSECRET"* && -z "$leak" ]] \
    && ok "$name: neither key's values in any output, argv or file" || bad "$name: a key leaked ($leak)"
}
PUBSPEC=t@1234567
pub "publish" "$PUBSPEC" "${KEY[@]}" "${OKEY[@]}" FV_ORACLE_R2_BUCKET=fv-oracle-test
[[ "$RC" == 0 ]] && grep -q 'published' <<<"$OUTPUT" && jq -e '.ok == true and .tree == "oracle/t/1234567" and .rev == "1234567"' "$O/oracle-t/r2up.json" >/dev/null \
  && ok "publish: exit 0, r2up.json ok for oracle/t/1234567" || bad "publish: rc $RC, $OUTPUT"
grep -qx "argv: $REPO/scripts/gpu/upstream/../r2-weights.py --key-prefix FV_ORACLE_R2 publish-dir oracle/t/1234567 $O/oracle-t/r2 --rev 1234567" "$TMP/calls.log" \
  && ok "publish: r2-weights.py --key-prefix FV_ORACLE_R2 publish-dir, the revision the up_sha" || bad "publish: argv: $(cat "$TMP/calls.log")"
[[ "$(sed -n 1p "$TMP/oenv.log")" == "oenv: oid=set osecret=set wid= bucket=fv-oracle-test" ]] \
  && ok "publish: the oracle key (and the configured bucket) in the command's environment, the weights' key not" || bad "publish: env: $(cat "$TMP/oenv.log")"
jq -e '.target == "t" and .up_sha7 == "1234567" and .image == "img:test"' "$O/oracle-t/r2/reference.json" >/dev/null \
  && ok "publish: reference.json names the target, the up_sha and the image" || bad "publish: reference.json"
# Only the weights' key in the env: refused, saying which secrets.
pub "publish without the oracle key" "$PUBSPEC" "${KEY[@]}"
[[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && grep -q 'oracle_r2_key=none' <<<"$OUTPUT" && grep -q 'fv_oracle_r2_access_key_id' "$O/oracle-t/r2up.json" \
  && jq -e '.ok == false' "$O/oracle-t/r2up.json" >/dev/null \
  && ok "publish without the oracle key: refused before anything, the weights' key not used, the secrets named" || bad "publish without: rc $RC, $OUTPUT"
# A 403: the step fails saying the oracle key cannot write the bucket.
: >"$TMP/fail-publish"
pub "publish refused" "$PUBSPEC" "${KEY[@]}" "${OKEY[@]}"
rm -f "$TMP/fail-publish"
[[ "$RC" != 0 ]] && jq -e '.ok == false and (.error | contains("R2 write refused (HTTP 403)") and contains("fv_oracle_r2_") and contains("fv-oracle-refs"))' "$O/oracle-t/r2up.json" >/dev/null \
  && ok "publish refused: HTTP 403 names the oracle secrets and the bucket" || bad "publish refused: rc $RC, $(cat "$O/oracle-t/r2up.json")"
for bad_spec in "t@123" "t" "../x@1234567" "t@ZZZZZZZ"; do
  pub "spec $bad_spec" "$bad_spec" "${KEY[@]}" "${OKEY[@]}"
  [[ "$RC" != 0 && ! -s "$TMP/calls.log" ]] && ok "spec '$bad_spec': refused" || bad "spec '$bad_spec': rc $RC, $OUTPUT"
done

# runpod-http.sh plan-upstream: the body's env.
plan() { # <K=V …>: the body's env as compact JSON
  env -i PATH="$PATH" HOME="$TMP" LC_ALL=C RUNPOD_API_KEY=test FV_PLAN_VOLUME="vol0 EU-RO-1" \
    UP_SHA=1234567890abcdef1234567890abcdef12345678 "$@" \
    bash "$ROOT/scripts/gpu/runpod-http.sh" plan-upstream 1234567 1234567-10261200 | jq -c '.env // {}'
}
R2='"FV_WEIGHTS_R2_ACCESS_KEY_ID":"{{ RUNPOD_SECRET_fv_r2_access_key_id }}","FV_WEIGHTS_R2_SECRET_ACCESS_KEY":"{{ RUNPOD_SECRET_fv_r2_secret_access_key }}"'
check_plan() { # <name> <want> <K=V …>
  local name="$1" want="$2" got
  shift 2
  got="$(plan "$@")"
  [[ "$got" == "$want" ]] && ok "plan-upstream $name: $got" || bad "plan-upstream $name: got $got, want $want"
}
check_plan "r2 step" "{$R2}" "UP_STEPS=info:box r2:sfwan21-1.3b oracle:sfwan13"
check_plan "r2 step after a tab" "{$R2}" "UP_STEPS=info:box"$'\t'"r2:sfwan21-1.3b oracle:sfwan13"
check_plan "r2 step in UP_STEPS_BG" "{$R2}" "UP_STEPS=info:box" "UP_STEPS_BG=r2:sfwan21-1.3b"
check_plan "no r2 step" "{}" "UP_STEPS=info:box weights:h3-diffusers oracle:fasth3-4step-vsa"
check_plan "a word holding r2:" "{}" "UP_STEPS=info:box xr2:y oracle:sfwan13"
OR2='"FV_ORACLE_R2_ACCESS_KEY_ID":"{{ RUNPOD_SECRET_fv_oracle_r2_access_key_id }}","FV_ORACLE_R2_SECRET_ACCESS_KEY":"{{ RUNPOD_SECRET_fv_oracle_r2_secret_access_key }}"'
check_plan "r2up step: the oracle key beside the weights'" "{$R2,$OR2}" "UP_STEPS=info:box r2:sfwan21-1.3b oracle:sfwan13 r2up:sfwan13@1234567"
check_plan "r2up step alone: the oracle key only" "{$OR2}" "UP_STEPS=info:box oracle:t r2up:t@1234567"
check_plan "r2up step in UP_STEPS_BG after a tab" "{$OR2}" "UP_STEPS=info:box" "UP_STEPS_BG=oracle:t"$'\t'"r2up:t@1234567"
check_plan "a word holding r2up:" "{}" "UP_STEPS=info:box xr2up:y oracle:sfwan13"
check_plan "with the Hub token" "{\"HF_TOKEN\":\"{{ RUNPOD_SECRET_fv_hf_token }}\",$R2}" "UP_STEPS=info:box weights:ltx25 r2:x oracle:t"
# The start command: with an r2 step the key leaves its environment on its
# first line (before the watchdogs, the file server, the clone) and goes back
# to pod.sh alone; without one, no R2 line at all.
cmd() { # <K=V …>: the body's start command
  env -i PATH="$PATH" HOME="$TMP" LC_ALL=C RUNPOD_API_KEY=test FV_PLAN_VOLUME="vol0 EU-RO-1" \
    UP_SHA=1234567890abcdef1234567890abcdef12345678 "$@" \
    bash "$ROOT/scripts/gpu/runpod-http.sh" plan-upstream 1234567 1234567-10261200 | jq -r '.cmd[2]'
}
CAPTURE='_fvr2_id="${FV_WEIGHTS_R2_ACCESS_KEY_ID:-}" _fvr2_secret="${FV_WEIGHTS_R2_SECRET_ACCESS_KEY:-}"; unset FV_WEIGHTS_R2_ACCESS_KEY_ID FV_WEIGHTS_R2_SECRET_ACCESS_KEY'
HANDOFF='FV_WEIGHTS_R2_ACCESS_KEY_ID="$_fvr2_id" FV_WEIGHTS_R2_SECRET_ACCESS_KEY="$_fvr2_secret" env '
C="$(cmd "UP_STEPS=info:box r2:sfwan21-1.3b oracle:sfwan13")"
[[ "$(head -1 <<<"$C")" == "$CAPTURE" ]] && ok "upstream start command: the key out of its environment on its first line" \
  || bad "upstream start command line 1: $(head -1 <<<"$C")"
[[ "$(grep -c '_fvr2_' <<<"$C")" == 2 ]] && grep -qF "${HANDOFF}" <<<"$C" \
  && [[ "$(grep -F "$HANDOFF" <<<"$C")" == *'bash $RUNNER/scripts/gpu/upstream/pod.sh "$OUT" >"$OUT/pod.out" 2>&1' ]] \
  && ok "upstream start command: the key back to pod.sh alone" || bad "upstream start command: the handoff: $(grep -n _fvr2_ <<<"$C")"
out="$(env -i PATH="$PATH" FV_WEIGHTS_R2_ACCESS_KEY_ID=AKIDtest0123 FV_WEIGHTS_R2_SECRET_ACCESS_KEY=secretvalue4567 \
  bash -c "$(head -1 <<<"$C"); env; echo \"held=\${#_fvr2_id}/\${#_fvr2_secret}\"")"
! grep -qE 'AKIDtest0123|secretvalue4567' <<<"$out" && grep -qx 'held=12/15' <<<"$out" \
  && ok "upstream start command: the shell holds the key, no child's environment does" || bad "upstream first line leaks: $out"
# An r2up step: the oracle key out of the environment on a line of its own and
# back to pod.sh alone, beside the weights' pair when there is an r2: step.
OCAPTURE='_fvor2_id="${FV_ORACLE_R2_ACCESS_KEY_ID:-}" _fvor2_secret="${FV_ORACLE_R2_SECRET_ACCESS_KEY:-}"; unset FV_ORACLE_R2_ACCESS_KEY_ID FV_ORACLE_R2_SECRET_ACCESS_KEY'
OHANDOFF='FV_ORACLE_R2_ACCESS_KEY_ID="$_fvor2_id" FV_ORACLE_R2_SECRET_ACCESS_KEY="$_fvor2_secret" '
C="$(cmd "UP_STEPS=info:box oracle:t r2up:t@1234567")"
[[ "$(head -1 <<<"$C")" == "$OCAPTURE" && "$(grep -c '_fvor2_' <<<"$C")" == 2 && "$(grep -c '_fvr2_' <<<"$C")" == 0 ]] \
  && [[ "$(grep -F "$OHANDOFF" <<<"$C")" == "${OHANDOFF}env "*'bash $RUNNER/scripts/gpu/upstream/pod.sh "$OUT" >"$OUT/pod.out" 2>&1' ]] \
  && ok "r2up start command: the oracle key out of its environment on its first line, back to pod.sh alone" || bad "r2up start command: $(grep -n _fvor2_ <<<"$C")"
C="$(cmd "UP_STEPS=info:box r2:sfwan21-1.3b oracle:t r2up:t@1234567")"
[[ "$(sed -n 1p <<<"$C")" == "$CAPTURE" && "$(sed -n 2p <<<"$C")" == "$OCAPTURE" ]] \
  && [[ "$(grep -F "${HANDOFF% env }" <<<"$C")" == "${HANDOFF% env } ${OHANDOFF}env "* ]] \
  && ok "r2 + r2up start command: the weights' pair, then the oracle pair, one handoff" || bad "r2 + r2up start command: $(sed -n 1,2p <<<"$C")"
out="$(env -i PATH="$PATH" FV_WEIGHTS_R2_ACCESS_KEY_ID=AKIDtest0123 FV_WEIGHTS_R2_SECRET_ACCESS_KEY=secretvalue4567 FV_ORACLE_R2_ACCESS_KEY_ID=ORACLEid0123 FV_ORACLE_R2_SECRET_ACCESS_KEY=oraclesecret4567 \
  bash -c "$(sed -n 1,2p <<<"$C"); env; echo \"held=\${#_fvr2_id}/\${#_fvor2_id}/\${#_fvor2_secret}\"")"
! grep -qE 'AKIDtest0123|secretvalue4567|ORACLEid0123|oraclesecret4567' <<<"$out" && grep -qx 'held=12/12/16' <<<"$out" \
  && ok "r2 + r2up start command: the shell holds both keys, no child's environment does" || bad "r2 + r2up first lines leak: $out"
C="$(cmd "UP_STEPS=info:box weights:h3-diffusers oracle:fasth3-4step-vsa")"
! grep -qE '_fvr2_|_fvor2_|FV_WEIGHTS_R2|FV_ORACLE_R2' <<<"$C" && ok "upstream start command without an r2 step: no R2 line" || bad "upstream: R2 lines without r2 step"

# sfwan13's r2 step and disk in lab/upstream.toml (scripts/gpu/oracle.sh's
# copy of them went with it, ADR-0019 §22.20).
grep -qF 'r2 = ["sfwan21-1.3b"]' "$ROOT/lab/upstream.toml" && grep -qx 'container_disk_gb = 180' "$ROOT/lab/upstream.toml" \
  && ok "lab/upstream.toml: sfwan13 fetches sfwan21-1.3b on a 180 GB disk" || bad "lab/upstream.toml: sfwan13's r2 / disk"

# upstream/oracle.sh's Wan 2.2 TI2V-5B references (ADR-0019 §22, S6): the
# functions cut from the script, oracle_cell stubbed to print its argv.
ORA="$ROOT/scripts/gpu/upstream/oracle.sh"
: >"$TMP/ora.sh"
for fn in oracle_wan22 oracle_fastwan22; do
  sed -n "/^$fn() {\$/,/^}\$/p" "$ORA" >>"$TMP/ora.sh"
  grep -q "^$fn() {\$" "$TMP/ora.sh" || { echo "upstream-r2: no $fn in upstream/oracle.sh" >&2; exit 2; }
done
wan_model() { # <fn> <uw>: the --model its oracle_cell gets
  env -i PATH="$PATH" bash -c '. "$1"; oracle_cell() { local p=""; for a in "$@"; do [[ "$p" == --model ]] && echo "$a"; p="$a"; done; }
    W=/workspace/weights UW="$2" UP=/up HERE=/h; "$3"' _ "$TMP/ora.sh" "$2" "$1"
}
for c in "oracle_wan22 wan22-ti2v-5b" "oracle_fastwan22 fastwan22-ti2v-5b"; do
  read -r fn tree <<<"$c"
  rm -rf "$TMP/uww"; mkdir -p "$TMP/uww/$tree"
  [[ "$(wan_model "$fn" "$TMP/uww")" == "/workspace/weights/$tree" ]] \
    && ok "$fn: the volume's $tree without a complete \$UW copy" || bad "$fn: without \$UW: $(wan_model "$fn" "$TMP/uww")"
  : >"$TMP/uww/$tree/.complete"
  [[ "$(wan_model "$fn" "$TMP/uww")" == "$TMP/uww/$tree" ]] \
    && ok "$fn: \$UW/$tree once its r2 step completed it" || bad "$fn: with \$UW: $(wan_model "$fn" "$TMP/uww")"
done
for t in "wan22-ti2v wan22-ti2v-5b" "fastwan22-ti2v fastwan22-ti2v-5b"; do
  read -r target tree <<<"$t"
  blk="$(awk -v n="name = \"$target\"" '$0 == n { f = 1; next } f && /^\[/ { exit } f' "$ROOT/lab/upstream.toml")"
  grep -qx "r2 = \[\"$tree\"\]" <<<"$blk" && grep -qx 'container_disk_gb = 210' <<<"$blk" && grep -qx 'steps = \[\]' <<<"$blk" \
    && ok "lab/upstream.toml: $target fetches $tree on 210 GB" || bad "lab/upstream.toml: $target: $blk"
done

if (( fail )); then echo "upstream-r2: FAILED" >&2; exit 1; fi
echo "upstream-r2: all ok"
