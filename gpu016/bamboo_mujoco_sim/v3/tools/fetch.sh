set -eu
f=blender-4.3.2-linux-x64.tar.xz
u=https://download.blender.org/release/Blender4.3
export f u
head -c 70000000 "$f" > p06
seq 7 36 |xargs -P 8 -n1 bash -c 'a=$(($0*10000000)); b=$((a+9999999)); if [ "$b" -gt 368852355 ];then b=368852355;fi; curl --retry 3 --max-time 120 -fsSL -r $a-$b "$u/$f" -o "$(printf p%02d "$0")"'
mkdir -p verified;cat p?? > verified/"$f"
cd verified
curl -fsSL $u/blender-4.3.2.sha256 |grep "$f" |sha256sum -c -
tar xf "$f"
ln -s blender-4.3.2-linux-x64/blender blender
./blender --version
